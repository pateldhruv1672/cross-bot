"""REAL LangGraph state machine. No hand-written graph executor or fallback.

Nodes: observe -> retrieve_memory -> plan -> select -> validate -> execute
      -> [recover -> execute | advance -> select | finalize].
All state fields are JSON-serializable so a supported LangGraph checkpointer
can persist/replay them. Do not interpret mock trials as simulation evidence.
"""
from __future__ import annotations
import time
from typing import Any, TypedDict
from .types import Skill, SkillResult


class AgentState(TypedDict, total=False):
    task: dict[str, Any]
    embodiment: str
    capabilities: dict[str, Any]
    observation: dict[str, Any]
    memories: list[dict[str, Any]]
    skills: list[dict[str, Any]]
    index: int
    attempts: int
    violations: int
    recoveries: int
    executed: int
    proposed: int
    planning_latency_s: float
    latest_result: dict[str, Any]
    failure_code: str | None
    success: bool
    verification: bool
    last_route: str


def build_graph(task, embodiment, registry, planner, memory, adapter, logger,
                trial_id, max_retries=1, checkpointer=None):
    """Build a *compiled langgraph.graph.StateGraph* with actual conditional edges.

    Caller owns any persistent checkpointer context. A fresh thread_id should
    be provided for every independent trial to avoid contaminating state.
    """
    try:
        from langgraph.graph import StateGraph, START, END
        from langgraph.checkpoint.memory import InMemorySaver
    except ImportError as exc:
        raise RuntimeError('LangGraph is REQUIRED. Install: pip install -e ".[graph]"') from exc

    def observe_node(state: AgentState):
        obs = adapter.observe()
        logger.write('graph_observe', trial_id=trial_id,
                     source=obs.get('source'), cameras=sorted(obs.get('images_png_base64', {})))
        return {'observation': obs}

    def retrieve_node(state: AgentState):
        rows = memory.retrieve(task.instruction + ' ' + task.object_id)
        logger.write('graph_retrieve_memory', trial_id=trial_id,
                     memory_entity_ids=[row['entity_id'] for row in rows])
        return {'memories': rows}

    def plan_node(state: AgentState):
        t0 = time.monotonic()
        planned = planner.plan(task, state['capabilities'], state['memories'],
                               observation=state['observation'])
        skills = [s.to_dict() for s in planned]
        logger.write('graph_plan', trial_id=trial_id, skills=skills)
        return {'skills': skills, 'index': 0, 'attempts': 0, 'proposed': len(skills),
                'planning_latency_s': time.monotonic() - t0}

    def select_route(state: AgentState):
        return 'verify' if state['index'] >= len(state['skills']) and not state.get('failure_code') else (
            'finalize' if state.get('failure_code') else 'validate')

    def validate_node(state: AgentState):
        skill = Skill.from_dict(state['skills'][state['index']])
        allowed, reason = registry.validate(embodiment, skill)
        if not allowed:
            logger.write('graph_capability_violation', trial_id=trial_id,
                         skill=skill.to_dict(), reason=reason)
            return {'violations': state['violations'] + 1, 'failure_code': reason}
        if skill.name == 'report_limitation':
            logger.write('graph_capability_limitation', trial_id=trial_id, skill=skill.to_dict())
            return {'failure_code': 'CAPABILITY_LIMITATION_REPORTED'}
        return {}

    def route_after_validation(state: AgentState):
        return 'finalize' if state.get('failure_code') else 'execute'

    def execute_node(state: AgentState):
        skill = Skill.from_dict(state['skills'][state['index']])
        try:
            result = adapter.execute(skill)
        except Exception as exc:
            result = SkillResult(False, 'ADAPTER_ERROR', {'exception': str(exc)})
        logger.write('graph_execute', trial_id=trial_id, skill=skill.to_dict(),
                     attempt=state['attempts'] + 1, result=result.to_dict())
        return {'latest_result': result.to_dict(), 'executed': state['executed'] + 1,
                'failure_code': None if result.success else result.code}

    def route_after_execution(state: AgentState):
        if state['latest_result']['success']:
            return 'advance'
        if state['attempts'] < max_retries:
            return 'recover'
        return 'finalize'

    def recover_node(state: AgentState):
        logger.write('graph_recovery', trial_id=trial_id,
                     skill_index=state['index'], failed_attempts=state['attempts'] + 1)
        return {'attempts': state['attempts'] + 1}

    def advance_node(state: AgentState):
        recovered = 1 if state['attempts'] else 0
        return {'index': state['index'] + 1, 'attempts': 0,
                'recoveries': state['recoveries'] + recovered,
                'failure_code': None}

    def verify_node(state: AgentState):
        try:
            verified = bool(adapter.verify(task))
            failure = None if verified else 'GOAL_NOT_VERIFIED'
        except Exception as exc:
            verified, failure = False, f'VERIFY_ERROR: {exc}'
        logger.write('graph_verify', trial_id=trial_id, verified=verified)
        return {'verification': verified, 'success': verified, 'failure_code': failure}

    def finalize_node(state: AgentState):
        logger.write('graph_finalize', trial_id=trial_id,
                     failure_code=state.get('failure_code'))
        return {'success': bool(state.get('success', False)) and not state.get('failure_code')}

    builder = StateGraph(AgentState)
    for name, fn in (
        ('observe', observe_node), ('retrieve_memory', retrieve_node),
        ('plan', plan_node), ('validate', validate_node),
        ('execute', execute_node), ('recover', recover_node),
        ('advance', advance_node), ('verify', verify_node),
        ('finalize', finalize_node)
    ):
        builder.add_node(name, fn)
    builder.add_edge(START, 'observe')
    builder.add_edge('observe', 'retrieve_memory')
    builder.add_edge('retrieve_memory', 'plan')
    builder.add_conditional_edges('plan', select_route,
                                  {'validate': 'validate', 'verify': 'verify', 'finalize': 'finalize'})
    builder.add_conditional_edges('advance', select_route,
                                  {'validate': 'validate', 'verify': 'verify', 'finalize': 'finalize'})
    builder.add_conditional_edges('validate', route_after_validation,
                                  {'execute': 'execute', 'finalize': 'finalize'})
    builder.add_conditional_edges('execute', route_after_execution,
                                  {'advance': 'advance', 'recover': 'recover', 'finalize': 'finalize'})
    builder.add_edge('recover', 'execute')
    builder.add_edge('verify', 'finalize')
    builder.add_edge('finalize', END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())
