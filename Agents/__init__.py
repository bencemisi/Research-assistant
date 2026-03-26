"""
Agents package for the agentic workflow.
Contains all agent implementations: supervisor, researcher, copywriter, and mathematician.
"""

from .supervisor import graph as supervisor_graph, SupervisorState
from .researcher import graph as research_agent
from .copywriter import graph as copywriter_agent

__all__ = [
    'supervisor_graph',
    'SupervisorState',
    'research_agent',
    'copywriter_agent',
]
