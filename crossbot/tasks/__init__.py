"""Multi-robot task layer: goal -> task graph -> capability-based allocation -> execution through the per-robot
LangGraph agents and AgentCanvas body graphs -> shared ledger with evidence. Environment-agnostic."""
from .graph import TaskGraph, TaskStep, instantiate
from .decompose import LLMDecomposer, ScriptedDecomposer
from .allocate import Allocator
from .executor import TaskRunner, mem_holds, mem_query
