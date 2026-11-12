"""Generalization proofs (symbolic/kinematic level; no physics, no trained policies):
 a) the SAME core runs the coffee task and the datacenter memory-replacement task; only --env-pack and the policy
    registry differ; allocations, bindings and ledger evidence come from shared memory;
 b) a new robot joins with a resume only: it gets the steps it can do and is refused the rest with reasons;
 c) the core is environment-agnostic (lint) and a policy swap is a registry edit.
"""
import copy, json, re
from pathlib import Path

import pytest
import yaml

from crossbot.core.envpack import load_envpack
from crossbot.core.resume import load_resumes
from crossbot.skills import load_catalog, load_registry
from crossbot.tasks import LLMDecomposer, ScriptedDecomposer, TaskRunner, instantiate
from crossbot.tasks.executor import _RecentRetriever, mem_query
from crossbot.vlm import ScriptedVLM

REPO = Path(__file__).resolve().parents[1]
CORE = ["crossbot/core", "crossbot/skills", "crossbot/tasks"]
BANNED = r"\b(coffee|datacenter|data center|servers?|racks?|dimms?|ram|mugs?|tray|espresso|guests?|go2|g1|xarm\w*|h1|ur5e\w*|unitree|revo2)\b"


def run(pack, template, **kw):
    tr = TaskRunner(pack, retriever_factory=_RecentRetriever, **kw)
    return tr, tr.run(instantiate(tr.pack, template))


def who(rep, step):
    return next(s for s in rep["steps"] if s["id"] == step).get("robot")


def test_core_is_environment_agnostic():
    hits = []
    for d in CORE:
        for f in (REPO / d).glob("*.py"):
            for i, line in enumerate(f.read_text().splitlines()):
                if re.search(BANNED, line, re.I):
                    hits.append(f"{f.relative_to(REPO)}:{i + 1}: {line.strip()}")
    assert not hits, "environment/robot specific words in core:\n" + "\n".join(hits)


def test_same_core_runs_coffee_and_datacenter():
    _, cof = run("coffee_lab", "serve_coffee")
    tr, dc = run("datacenter", "replace_faulty_memory")
    assert cof["achieved"] and dc["achieved"], (cof["steps"], dc["steps"])
    assert cof["registry"].endswith("coffee_lab.yaml") and dc["registry"].endswith("datacenter.yaml")
    assert cof["body"] == dc["body"] == "agentcanvas"
    # coffee: user's serving workflow roles
    assert who(cof, "survey_seating") == "go2" and who(cof, "brew") == "xarm7_bimanual"
    assert who(cof, "cup_to_tray") == "xarm7_bimanual" and who(cof, "carry_tray") == "g1"
    # datacenter: Go2 finds the fault, G1 moves the unit (opening the hall door), the xArm swaps the module
    assert who(dc, "survey_racks") == "go2" and who(dc, "extract") == "g1" and who(dc, "remove_failed") == "xarm7_bimanual"
    assert who(dc, "insert_spare") == "xarm7_bimanual" and who(dc, "reinstall") == "g1"
    log = [(l["robot"], l["skill"]) for l in dc["world_log"]]
    assert ("g1", "open_door") in log and log.index(("g1", "open_door")) < log.index(("g1", "extract_unit"))
    # late-bound facts came from shared memory after observation, never from the scenario file
    assert dc["bindings"]["faulty_server"]["value"] == "srv_b3_u20"
    assert dc["bindings"]["faulty_slot"]["value"] == "srv_b3_u20_dimm_b1"
    assert all(b["source"] == "shared memory" for b in dc["bindings"].values())
    # every step verified in the ledger with evidence
    for st in dc["ledger"]["steps"].values():
        assert st["status"] == "done_verified" and st["evidence"]


def test_memory_has_no_fault_before_the_survey():
    tr = TaskRunner("datacenter", retriever_factory=_RecentRetriever)
    tr.observe_all()                                         # robots look around from their docks
    assert mem_query(tr.canvas.g, "status(?x, fault)") == []
    assert ("srv_b3_u20", "status", "fault") in tr.world.facts.f    # it is true in the world, but nobody has seen it


def test_kinematic_and_payload_refusals_have_reasons():
    _, hi = run("datacenter", "replace_faulty_memory", variant="dimm_fault_b3_u40")
    ex = next(s for s in hi["steps"] if s["id"] == "extract")
    assert ex["status"] == "blocked" and "outside g1's hand height range" in ex["reason"]
    _, heavy = run("datacenter", "replace_faulty_memory", variant="standard_1u_b3_u20")
    ex = next(s for s in heavy["steps"] if s["id"] == "extract")
    assert ex["status"] == "blocked" and "weighs 12 kg > payload 4 kg" in ex["reason"]


def test_onboarding_by_resume_only():
    """H1 (no hands) and a UR5e cell join the datacenter fleet with no code change; the xArm is taken out."""
    tr, rep = run("datacenter", "replace_faulty_memory", deployments={"h1": None, "ur5e_cell": "bench"}, exclude_robots=("xarm7_bimanual",))
    assert set(rep["fleet"]) == {"go2", "g1", "h1", "ur5e_cell"}
    cap = rep["capability_table"]
    assert cap["survey_racks"]["h1"] == "ok"                                            # generic Nav2 + perception defaults
    assert any("end-effector" in r for r in cap["extract"]["h1"])                        # no hands: refused, with reason
    assert any("no binding for extract_unit" in r for r in cap["extract"]["ur5e_cell"])  # no policy for this skill
    assert any("needs a mobile base" in r for r in cap["carry_to_bench"]["ur5e_cell"])        # fixed cell cannot carry
    assert rep["achieved"], rep["steps"]
    assert who(rep, "remove_failed") == "ur5e_cell" and who(rep, "insert_spare") == "ur5e_cell"
    pol = next(s for s in rep["steps"] if s["id"] == "remove_failed")["attempts"][0]["chosen"]["policy"]
    assert pol["source"] == "default" and pol["status"] == "planned"                      # honest: cross-embodiment policy not trained
    ref = next(s for s in rep["steps"] if s["id"] == "extract")["attempts"][0]["refused"]
    assert "h1" in ref and any("needs 2 grippers/hands, body has 1" in r for r in ref["ur5e_cell"])   # resolved params: payload/grippers


def test_unknown_or_undeployed_robot_is_refused():
    tr = TaskRunner("datacenter", retriever_factory=_RecentRetriever, deployments={"ur5e_cell": "no_such_mount"})
    assert "ur5e_cell" not in tr.world.R and "deployment.mount" in tr.world.undeployed["ur5e_cell"]


def test_policy_swap_is_a_registry_edit(tmp_path):
    d = yaml.safe_load(open(REPO / "configs/skills/registries/datacenter.yaml"))
    d["include"] = [str(REPO / "configs/skills/registries/common.yaml")]
    d["policies"]["xarm7_bimanual/remove_module_cloak"] = {"kind": "vla", "backend": "cloak", "embodiment": "xarm7_bimanual", "status": "planned"}
    d["bindings"]["xarm7_bimanual"]["remove_module"] = "xarm7_bimanual/remove_module_cloak"
    p = tmp_path / "datacenter_cloak.yaml"; p.write_text(yaml.safe_dump(d))
    tr = TaskRunner("datacenter", registry=load_registry(str(p)), retriever_factory=_RecentRetriever)
    rep = tr.run(instantiate(tr.pack, "replace_faulty_memory"))
    rm = [l for l in rep["world_log"] if l["skill"] == "remove_module"][0]
    assert rm["policy"]["key"] == "xarm7_bimanual/remove_module_cloak" and rm["policy"]["backend"] == "cloak" and rep["achieved"]


def test_llm_decomposer_is_validated():
    pack, cat = load_envpack("datacenter"), load_catalog()
    good = ScriptedVLM({"decompose": lambda p, i: {"task": "replace_faulty_memory", "params": {"spare": "spare_dimm_2"}}})
    g, info = LLMDecomposer(good).decompose("one of the servers needs its RAM replaced, use spare_dimm_2", pack, cat)
    assert g.params["spare"] == "spare_dimm_2" and g.source == "llm_template" and "replace_faulty_memory" in good.calls[0]["prompt"]
    sneaky = ScriptedVLM({"decompose": lambda p, i: {"task": "replace_faulty_memory", "params": {"spare": "dimm_a1_u8_a1"}}})
    g2, info2 = LLMDecomposer(sneaky).decompose("one of the servers needs its RAM replaced", pack, cat)
    assert g2.params["spare"] == "spare_dimm_1" and info2["ungrounded_params_reverted_to_default"] == {"spare": "dimm_a1_u8_a1"}
    bad = ScriptedVLM({"decompose": lambda p, i: {"task": "replace_faulty_memory", "params": {"spare": "dimm_from_nowhere"}}})
    with pytest.raises(ValueError, match="not a known entity id"):
        LLMDecomposer(bad).decompose("x", pack, cat)
    custom = ScriptedVLM({"decompose": lambda p, i: {"task": None, "steps": [{"id": "a", "skill": "teleport", "params": {}}]}})
    with pytest.raises(ValueError, match="unknown skill"):
        LLMDecomposer(custom).decompose("x", pack, cat)


def test_packs_are_valid_and_registry_format_published():
    for name in ("coffee_lab", "datacenter"):
        p = load_envpack(name)
        pri = p.load_priors()
        assert pri.source == "layout" and p.concepts and p.tasks
        reg = load_registry(p.registry)
        assert reg.env_pack == name and "generic/nav2_lidar" in reg.policies
    dc = load_envpack("datacenter")
    occ = yaml.safe_load(open(dc.path(dc.maps["occupancy"])))
    head = open(dc.path("maps/" + occ["image"]), "rb").read(20).split(b"\n")
    assert head[0] == b"P5" and occ["resolution"] == 0.05


def test_llm_agent_failure_falls_back_to_pinned_and_is_recorded():
    def plan(p, i):
        raise ValueError("VLM reply has no JSON object (simulated)")
    tr = TaskRunner("coffee_lab", retriever_factory=_RecentRetriever, agent_llm=ScriptedVLM({"plan": plan}))
    rep = tr.run(instantiate(tr.pack, "serve_coffee"), use_llm_agents=True)
    assert rep["achieved"] and len(rep["deviations"]) == len(rep["steps"])
    assert all("simulated" in d["error"] for d in rep["deviations"])
    assert tr.llm_agents["xarm7_bimanual"].local is tr.agents["xarm7_bimanual"].local


def test_object_already_held_cannot_be_picked_again():
    tr = TaskRunner("coffee_lab", retriever_factory=_RecentRetriever)
    w = tr.world
    w.facts.add("mug_1", "held_by", "xarm7_bimanual")
    ok, why = w.check_pre("xarm7_bimanual", "pick", {"object": "mug_1"}) if hasattr(w, "check_pre") else (None, None)
    r = w.execute("xarm7_bimanual", {"action": "pick", "target": "mug_1", "args": {}})
    assert not r["success"] and "held_by" in (r.get("failure_reason") or "")
