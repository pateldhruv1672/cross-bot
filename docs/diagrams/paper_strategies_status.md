# Paper strategies: implementation status (2026-11-12)

Companion to [`paper_strategies.mmd`](paper_strategies.mmd). Audited against `main` @ `1e24017` and the named branches, by searching the code and reading the result files. **Done** means implemented with evidence; **partial** means building blocks exist but the stated comparison has not been run.

**Verified update (16:07 PT):** S1/S2 comparisons now have synthetic symbolic results at `integration/strategy-mem` @ `6aced9a` (publication pending at last check). S12/S13 and E9 have privileged-symbolic results at published `integration/strategy-exec` @ `21b5716`; E4 has attribution/continuation evidence only. These are not physics, hardware or paper-equivalent readiness. Other rows retain the earlier audit until their owner reports are verified. Negative results and failed gates are retained.

| ID | Strategy | Status | Evidence |
|---|---|---|---|
| S0 | GraphRAG time-aware vs BM25, dense, hybrid, temporal | **Done** | `crossbot/retrieval/{retrievers,graphrag,neo4j_retrievers}.py`; `docs/results/bench_heldout_2026-11-11.md`, `bench_heldout_neo4j_2026-11-11.md`, `bench_scale_neo4j_2026-11-11.md`. Filtered retrieval (#61, merged read-side only at `57ae463`; write default still perception): `docs/results/filtered_retrieval_2026-11-12.md` |
| S1 | Memory ablation | Implemented + synthetic held-out run | `integration/strategy-mem` @ `6aced9a`: prereg `96c800a` before results `1dc4652`; full vs graph answer accuracy +0.146 [0.120,0.175]. Scripted analyzer, captioned keyframes, fixed-rule reader; no pixels/LLM reader. |
| S2 | Keep-source, evidence gate, routines | Synthetic comparisons run; trust supersession incomplete | Same branch/prereg. Keep-source history +0.679, current state 0 change. Gate current-answer effect -0.021 [-0.079,+0.033], person subgroup post-hoc -0.175. Recent routines vs frozen +0.263; only 13/40 changes adapt within 6h. Trust-class supersession untested. |
| S3 | EEF-origin pointmap inputs vs RGB policy | Stage0 pipeline verified; E1 NOT RUN | Published integration/strategy-policy4e29f65; quantization and loader pass. No trained-policy comparison. |
| S4 | Gripper-frame states/actions vs joints | Stage0 pipeline verified; E1 NOT RUN | FK0.0131mm; inverse2e-16m; IK9.7e-10m but max joint deviation0.0247rad. No closed-loop policy comparison. |
| S5 | Gripper masks and flat-mount transfer | Stage0 pipeline verified; E2 NOT RUN | Cloak-renderer masks/export/loader pass. Sim mount matches flat stand. Smoke blocked; no transfer-success evidence. |
| S6 | Persistent tracks, stateless re-detection, containment | Implemented + synthetic and recorded-Isaac evaluation | Published `integration/strategy-track` @ `0af99bd`, prereg/code85c6186 before results. Synthetic hidden PRA difference +0.631; recorded15episodes/SAM3 +0.642. Stateless hidden PRA is zero by definition. Containment-alone +0.004 CI includes zero; motion-model diagnostic improves containment but defaults unchanged. False containment6/15recorded episodes; persistent MOTA -0.02 vs stateless0.26. No hardware. |
| S7 | Shared memory and continuation | Implemented + symbolic held-out run | Published `integration/strategy-share` @ `e1f4087` (base57ae463), prereg3ce1561. 750 runs; stop cases110/condition. Main ledger completes5, escalates0, fails10, strands95; continuation completes30, escalates40, fails10, strands30, repeats0. No physical/multiprocess/DB-backed experimental run. |
| S8 | Claim, fixed, discussion, peer negotiation | Implemented + symbolic held-out comparison | Published `integration/strategy-alloc` @ `662e9b9`, prereg `c02da99`, 840runs and646Qwen calls. Nominal/burst all100%; dropout claim0.624/0.546 vsfixed0.343/0.343. Negotiation coffee14/30vsclaim26/30: counter-window makes location evidence stale. Defaults unchanged. |
| S9 | Capability-filtered retrieval + can/should labels | Implemented + synthetic plan classification | Same branch, prerega1256ab. 204 Qwen calls (4 timeouts, no retries); violations main5/30, filter6/32, labels0/33, both0/33. Filter alone exposes main transfer_verdict missing gripper count; empty blocked plans can be misread as achieved. Not executed. |
| S10 | Replan every step vs progress-triggered vs completion detector | Partial | Only the replan-every-step agent loop (`crossbot/agent/graph.py`); no progress trigger or completion detector |
| S11 | Facts in prompt vs generated reference vs none | Not started | No comparison; prompt development runs only (`integration/agentic-memory-e2e`, area D) |
| S12 | Code-agent executive, program-level KDLoop | Implemented + symbolic comparison, negative result | `integration/strategy-exec` @ `21b5716`, prereg `3b8b976`. New tasks code 6/15, loop 7/15, authored recipes 13/15; known tasks code 0/6 vs fixed 6/6. 41 Qwen calls. Loop adapts programs, not the full paper agent design. Deployment OFF. |
| S13 | Per-stage failure attribution | Implemented; pre-registered target FAILED | Same branch/prereg, 28 held-out symbolic runs: 0.786 vs predicted 0.90, recovered failures 6/7. Post-hoc timeline fix `d4c9524` gives 0.857 but needs a fresh held-out set. In-process event log, no distributed DB/physics evidence. |

| Experiment | Status | Notes |
|---|---|---|
| E-Mem retrieval | **Run** | Synthetic lab benchmark. Scale run (330 queries, Neo4j): GraphRAG hit@1 0.85, MRR 0.86, stale-above-gold 0.09; BM25 0.38 / 0.54 / 0.45 |
| E1 depth for policy | Not run | No policy trained |
| E2 flat-mount transfer | Not run | |
| E3 object memory | Synthetic + recorded-Isaac runs | 50synthetic seeds x6scenarios,15recorded Isaac/SAM3episodes. Strong hidden-memory score, but moving-object association lags and false/stale entities remain. Recorded data has no true containment, so containment evidence synthetic-only. PRA is a locally defined5cm metric, not an established OCC4M PRA definition. |
| E4 cross-robot continuation | Symbolic held-out run | S7 750 runs plus S13 attribution evidence. Ledger continuation avoids repeated side effects but leaves30/110 stranded and escalates40/110. No Neo4j-clock experimental run; DB suite is separate. |
| E5 coordination | Symbolic discrete-event run | No true simultaneous robot execution: zero double claims is not proof of race freedom. LLM adds6-31s wall time excluded from virtual timeline. Camera reach mismatch limits reassignment; negotiation early close, stale cached choice and repeated abstain writes remain. |
| E6 capability-aware sharing | Synthetic plan classification | 204 model calls, no execution; labels remove5 paired violations, no new ones. Capability filter alone gives no demonstrated benefit. |
| E7 planner calls vs cost | Not run | |
| E8 memory to policy | Not run | |
| E9 adaptation cost | Symbolic run | S12 figures above; graph diff only bridge node differs; program-loop cache ignores parameters (known defect), no claim of paper-faithful KDLoop. |

All evidence above is simulation or symbolic; nothing has run on hardware.

## Verification of new strategy packages

S1/S2: exact-head suite 764 passed, 5 optional skips; log `a928e7de...` has no DB skip lines but omits effective DB address, so endpoint not independently attested. S12/S13: exact clean published head, 779 passed, 5 optional skips, log `96176392...` records disposable `bolt://127.0.0.1:7710` connectivity. No GPU/Isaac/hardware runs. All execution stays OFF.

S7/S9 verification: pre-registration commits precede results at `e1f4087`; clean exact published SHA. Full test log `5cfa24094e6e7d2682ffe3c48ef5f3f543cdbf4cdfc6e9d32bcacf29fe199d89` records effective disposable Neo4j `:7707`, 836 passed/5 optional skips, EXIT0. S9 base57ae463 includes #61; this deviation is recorded.

S6/E3 verification: exact clean published0af99bda2f6d188d6492c2565fddbda6eff76ae9; pre-registration85c6186 before results0af99bd. DB suite log `789dc3d1b7dc58d82e4caff688c705dd031ec5e8e9dec20718dfbda272abe254` records effective disposableNeo4j:7706;764passed/5optional skips EXIT0. Motion-model default remainsOFF; no new cover-scene capture authorized.

S8/E5 verification: clean published `662e9b93304b76f46a14348f98c50ffa46873609`; code56e0842 -> preregc02da99 -> results662e9b9. Exact-head suite759passed/5optional skips, noDB skip lines; author reports own:7708 but suite log omits effective endpoint, so endpoint not independently attested. No physical/concurrent deployment evidence; no defaults enabled.

## Policy checkpoint verified 18:11 PT

Published policy4e29f651ef726fbe1d5530ba4ec6948792f5b5d0. Actual report docs/results/strategies/policy_2026-11-12.md and primary full-suite log inspected. Preregistrationf7233e4 before results2b31a75; precision-only measurement rerun8acb4f8 disclosed. Recorded Isaac train-only76episodes/7825frames;10held-out episodes never loaded. Five loader-QA exports pass;2442/2442pointmaps exact; LeRobot58passed. Exact clean published-head suite797passed/11optional skips,0DBskips,EXIT0, effective bolt://127.0.0.1:7711; log sha256 af50c4ea6bcfacad001121b2273f65c552f4fd915b235266d423bf85edee3c52. No policy trained; E1/E2 notrun; SmolVLA smoke waiting collector slot.

Superseded blockers: newHFtoken accesses PaliGemma tokenizer files(fullmodelload untested); B1depth3primary/B2pointmapablation chosen18:06; CC-BY4 for owncontributions conditionallyapproved subjectaudit. Dataset/export/contact/camera QA, training authorization and Cloak serving/retargeting/closedloop remain open. S10/S11+E7/E8 progress is implemented/inprogress per live owner26f8ecc, NOT verified finalresults; old rows above remain historical until report verification.
