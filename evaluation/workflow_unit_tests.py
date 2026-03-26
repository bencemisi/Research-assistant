"""
Workflow Unit Tests - Workflow Accuracy Measurement with Integrated Metrics

This module contains 3 unit tests:
1. Blog post generation full workflow
2. LinkedIn post generation full workflow
3. Research only workflow

The tests measure:
- Expected vs actual agent call sequences
- Expected vs actual tool call sequences
- Researcher agent metrics (relevance, completeness, source quality, etc.)
- Copywriter agent metrics (research utilization, coherence, writing quality, etc.)
- Workflow evaluator metrics (coherence, end-to-end quality)
- Overall workflow accuracy
"""

import asyncio
import sys
import time
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent))

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.types import RunnableConfig
from Agents.supervisor import graph as supervisor_graph, SupervisorState

# Import metric evaluators
from researcher_metrics import ResearcherEvaluator, ResearchMetrics
from copywriter_metrics import CopywriterEvaluator, CopywriterMetrics
from workflow_evaluator import WorkflowEvaluator, WorkflowMetrics


class WorkflowStep(Enum):
    """Workflow step enumeration"""
    SUPERVISOR = "supervisor"
    RESEARCHER = "researcher"
    COPYWRITER = "copywriter"
    TOOL_SEARCH_WEB = "search_web"
    TOOL_EXTRACT_CONTENT = "extract_content_from_webpage"
    TOOL_GENERATE_RESEARCH = "generate_research_report"
    TOOL_REVIEW_REPORTS = "review_research_reports"
    TOOL_GENERATE_BLOG = "generate_blog_post"
    TOOL_GENERATE_LINKEDIN = "generate_linkedin_post"


@dataclass
class ExpectedWorkflow:
    """Expected workflow definition"""
    name: str
    description: str
    user_query: str
    expected_agent_sequence: List[str]
    expected_tool_sequence: List[str]
    expected_min_agents: int
    expected_min_tools: int


@dataclass
class WorkflowTestResult:
    """Workflow test result with integrated metrics"""
    test_name: str
    success: bool
    execution_time: float
    
    # Workflow accuracy metrics (sequence-based)
    expected_agents: List[str]
    actual_agents: List[str]
    agent_accuracy: float
    agent_count_match: bool
    
    actual_agents_unique: List[str]
    agent_unique_accuracy: float
    
    expected_tools: List[str]
    actual_tools: List[str]
    tool_accuracy: float
    tool_count_match: bool
    
    actual_tools_unique: List[str]
    tool_unique_accuracy: float
    
    overall_accuracy: float
    workflow_correct: bool
    
    # Researcher metrics (from researcher_metrics.py)
    researcher_metrics: Optional[ResearchMetrics]
    
    # Copywriter metrics (from copywriter_metrics.py)
    copywriter_metrics: Optional[CopywriterMetrics]
    
    # Workflow evaluator metrics (from workflow_evaluator.py)
    workflow_metrics: Optional[WorkflowMetrics]
    
    # Detailed information
    missing_agents: List[str]
    extra_agents: List[str]
    missing_tools: List[str]
    extra_tools: List[str]
    
    # Errors
    errors: List[str]


class WorkflowMonitor:
    """Workflow monitor - tracks agent and tool calls, collects data for metrics"""
    
    def __init__(self):
        self.agent_calls: List[str] = []
        self.tool_calls: List[str] = []
        self.start_time: float = 0
        self.end_time: float = 0
        
        # Data collection for metrics evaluation
        self.messages: List[Any] = []  # All messages for analysis
        self.research_report: Optional[Dict[str, Any]] = None
        self.search_results: List[Dict[str, Any]] = []
        self.copywriter_content: Optional[str] = None
        self.content_type: str = ""
        self.content_title: str = ""
        self.final_state: Optional[Dict[str, Any]] = None
    
    def reset(self):
        """Reset monitor"""
        self.agent_calls.clear()
        self.tool_calls.clear()
        self.start_time = 0
        self.end_time = 0
        self.messages.clear()
        self.research_report = None
        self.search_results.clear()
        self.copywriter_content = None
        self.content_type = ""
        self.content_title = ""
        self.final_state = None
    
    def log_agent_call(self, agent_name: str):
        """Log agent call"""
        self.agent_calls.append(agent_name)
    
    def log_tool_call(self, tool_name: str):
        """Log tool call"""
        self.tool_calls.append(tool_name)
    
    def collect_message(self, message: Any):
        """Collect message for later analysis"""
        self.messages.append(message)
    
    def get_execution_time(self) -> float:
        """Get execution time"""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return 0.0
    
    def get_unique_agent_sequence(self) -> List[str]:
        """
        Get agent sequence with consecutive duplicates and supervisor↔researcher cycles removed
        
        This removes:
        1. Consecutive duplicate agent calls (e.g., [researcher, researcher] -> [researcher])
        2. Repeated supervisor↔researcher cycles before copywriter
           (e.g., [supervisor, researcher, supervisor, researcher, supervisor] -> [supervisor, researcher, supervisor])
        
        Returns:
            List[str]: Agent sequence with duplicates and cycles removed
        """
        if not self.agent_calls:
            return []
        
        # Step 1: Remove consecutive duplicates
        unique_sequence = [self.agent_calls[0]]
        for agent in self.agent_calls[1:]:
            if agent != unique_sequence[-1]:
                unique_sequence.append(agent)
        
        # Step 2: Find copywriter position
        copywriter_pos = None
        for i, agent in enumerate(unique_sequence):
            if agent == "copywriter":
                copywriter_pos = i
                break
        
        # Step 3: Collapse supervisor↔researcher cycles before copywriter
        if copywriter_pos is not None and copywriter_pos >= 3:
            pre_copywriter = unique_sequence[:copywriter_pos]
            post_copywriter = unique_sequence[copywriter_pos:]
            
            # Look for repeating [supervisor, researcher, supervisor] pattern
            # and collapse it to just one occurrence
            collapsed = []
            i = 0
            while i < len(pre_copywriter):
                # Check if we're at the start of a supervisor→researcher→supervisor cycle
                if (i + 2 < len(pre_copywriter) and
                    pre_copywriter[i] == "supervisor" and
                    pre_copywriter[i + 1] == "researcher" and
                    pre_copywriter[i + 2] == "supervisor"):
                    
                    # Add the pattern once
                    if not collapsed or collapsed[-1] != "supervisor":
                        collapsed.extend(["supervisor", "researcher", "supervisor"])
                    
                    # Skip all subsequent repetitions of this pattern
                    i += 3
                    while (i + 1 < len(pre_copywriter) and
                           pre_copywriter[i] == "researcher" and
                           pre_copywriter[i + 1] == "supervisor"):
                        i += 2  # Skip the repeated researcher→supervisor
                else:
                    collapsed.append(pre_copywriter[i])
                    i += 1
            
            unique_sequence = collapsed + post_copywriter
        
        return unique_sequence
    
    def get_unique_tool_sequence(self) -> List[str]:
        """
        Get tool sequence with consecutive duplicates removed
        
        This removes consecutive duplicate tool calls while preserving the overall flow.
        Example: [web_search, web_search, extract..., web_search] -> [web_search, extract..., web_search]
        
        Returns:
            List[str]: Tool sequence with consecutive duplicates removed
        """
        if not self.tool_calls:
            return []
        
        unique_sequence = [self.tool_calls[0]]
        for tool in self.tool_calls[1:]:
            if tool != unique_sequence[-1]:
                unique_sequence.append(tool)
        return unique_sequence


# ============================================================================
# TEST DEFINITIONS
# ============================================================================

def get_blog_post_test() -> ExpectedWorkflow:
    """Blog post generation test definition"""
    return ExpectedWorkflow(
        name="blog_post_generation",
        description="Full blog post generation workflow - Supervisor → Researcher → Supervisor → Copywriter",
        user_query="Write a blog post about the latest trends in artificial intelligence",
        expected_agent_sequence=[
            "supervisor",
            "researcher",
            "supervisor", 
            "copywriter",
            "supervisor"
        ],
        expected_tool_sequence=[
            "handoff_to_subagent",  # supervisor -> researcher
            "search_web",
            "extract_content_from_webpage",
            "generate_research_report",
            "handoff_to_subagent",  # supervisor -> copywriter
            "review_research_reports",
            "generate_blog_post"
        ],
        expected_min_agents=4,  # supervisor (min 2x), researcher, copywriter
        expected_min_tools=6    # minimum 6 tool calls
    )


def get_linkedin_post_test() -> ExpectedWorkflow:
    """LinkedIn post generation test definition"""
    return ExpectedWorkflow(
        name="linkedin_post_generation",
        description="Full LinkedIn post generation workflow - Supervisor → Researcher → Supervisor → Copywriter",
        user_query="What is the top 5 AI news on the internet. Generate a LinkedIn post about them.",
        expected_agent_sequence=[
            "supervisor",
            "researcher",
            "supervisor",
            "copywriter",
            "supervisor"
        ],
        expected_tool_sequence=[
            "handoff_to_subagent",  # supervisor -> researcher
            "search_web",
            "extract_content_from_webpage",
            "generate_research_report",
            "handoff_to_subagent",  # supervisor -> copywriter
            "review_research_reports",
            "generate_linkedin_post"
        ],
        expected_min_agents=4,
        expected_min_tools=6
    )


def get_research_only_test() -> ExpectedWorkflow:
    """Research only test definition"""
    return ExpectedWorkflow(
        name="research_only",
        description="Research only workflow - Supervisor → Researcher → Supervisor",
        user_query="Research the oldest living person.",
        expected_agent_sequence=[
            "supervisor",
            "researcher",
            "supervisor"
        ],
        expected_tool_sequence=[
            "handoff_to_subagent",  # supervisor -> researcher
            "search_web",
            "extract_content_from_webpage",
            "generate_research_report"
        ],
        expected_min_agents=3,
        expected_min_tools=4
    )




# BLOG POST TESTS (10 English)

def get_blog_electric_vehicles() -> ExpectedWorkflow:
    """Blog: Electric vehicles"""
    return ExpectedWorkflow(
        name="blog_electric_vehicles_en",
        description="Blog post about electric vehicles",
        user_query="Write a blog post about the latest developments in electric vehicle technology",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_rainforests() -> ExpectedWorkflow:
    """Blog: Rainforest conservation"""
    return ExpectedWorkflow(
        name="blog_rainforests_en",
        description="Blog post about rainforest conservation",
        user_query="Write a blog post about current rainforest conservation efforts and their impact",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_skyscrapers() -> ExpectedWorkflow:
    """Blog: Modern skyscrapers"""
    return ExpectedWorkflow(
        name="blog_skyscrapers_en",
        description="Blog post about modern skyscrapers",
        user_query="Write a blog post about the tallest skyscrapers being built in 2025",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_quantum_computing() -> ExpectedWorkflow:
    """Blog: Quantum computing breakthroughs"""
    return ExpectedWorkflow(
        name="blog_quantum_computing_en",
        description="Blog post about quantum computing",
        user_query="Write a blog post about recent breakthroughs in quantum computing technology",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_tech_stocks() -> ExpectedWorkflow:
    """Blog: Tech stock performance"""
    return ExpectedWorkflow(
        name="blog_tech_stocks_en",
        description="Blog post about tech stocks",
        user_query="Write a blog post about the performance of major tech stocks in October 2025",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_climate_summit() -> ExpectedWorkflow:
    """Blog: Climate change summit"""
    return ExpectedWorkflow(
        name="blog_climate_summit_en",
        description="Blog post about climate summit",
        user_query="Write a blog post about the outcomes of the latest UN climate change summit",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_us_elections() -> ExpectedWorkflow:
    """Blog: US elections"""
    return ExpectedWorkflow(
        name="blog_us_elections_en",
        description="Blog post about US elections",
        user_query="Write a blog post about the key issues in the upcoming US presidential elections",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_ukraine_conflict() -> ExpectedWorkflow:
    """Blog: Ukraine conflict developments"""
    return ExpectedWorkflow(
        name="blog_ukraine_conflict_en",
        description="Blog post about Ukraine conflict",
        user_query="Write a blog post about the latest developments in the Ukraine conflict",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_mrna_vaccines() -> ExpectedWorkflow:
    """Blog: mRNA vaccine innovations"""
    return ExpectedWorkflow(
        name="blog_mrna_vaccines_en",
        description="Blog post about mRNA vaccines",
        user_query="Write a blog post about new applications of mRNA vaccine technology",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_world_cup() -> ExpectedWorkflow:
    """Blog: World Cup highlights"""
    return ExpectedWorkflow(
        name="blog_world_cup_en",
        description="Blog post about World Cup",
        user_query="Write a blog post about the most memorable moments from the latest FIFA World Cup",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )


# LINKEDIN POST TESTS (10 English)

def get_linkedin_autonomous_cars() -> ExpectedWorkflow:
    """LinkedIn: Autonomous vehicles"""
    return ExpectedWorkflow(
        name="linkedin_autonomous_cars_en",
        description="LinkedIn post about autonomous vehicles",
        user_query="What are the latest news about autonomous vehicle regulations? Generate a LinkedIn post.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_ocean_cleanup() -> ExpectedWorkflow:
    """LinkedIn: Ocean cleanup projects"""
    return ExpectedWorkflow(
        name="linkedin_ocean_cleanup_en",
        description="LinkedIn post about ocean cleanup",
        user_query="Generate a LinkedIn post about the top 3 ocean cleanup projects making progress.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_green_buildings() -> ExpectedWorkflow:
    """LinkedIn: Green building innovations"""
    return ExpectedWorkflow(
        name="linkedin_green_buildings_en",
        description="LinkedIn post about green buildings",
        user_query="What are the most innovative green building designs of 2025? Generate a LinkedIn post.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_ai_healthcare() -> ExpectedWorkflow:
    """LinkedIn: AI in healthcare"""
    return ExpectedWorkflow(
        name="linkedin_ai_healthcare_en",
        description="LinkedIn post about AI in healthcare",
        user_query="What are the top 5 AI breakthroughs in healthcare? Generate a LinkedIn post.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_ev_stocks() -> ExpectedWorkflow:
    """LinkedIn: Electric vehicle stocks"""
    return ExpectedWorkflow(
        name="linkedin_ev_stocks_en",
        description="LinkedIn post about EV stocks",
        user_query="What are the top performing electric vehicle stocks this quarter? Generate a LinkedIn post.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_energy_crisis() -> ExpectedWorkflow:
    """LinkedIn: Energy crisis news"""
    return ExpectedWorkflow(
        name="linkedin_energy_crisis_en",
        description="LinkedIn post about energy crisis",
        user_query="What are the latest developments in the global energy crisis? Generate a LinkedIn post.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_eu_regulations() -> ExpectedWorkflow:
    """LinkedIn: EU tech regulations"""
    return ExpectedWorkflow(
        name="linkedin_eu_regulations_en",
        description="LinkedIn post about EU regulations",
        user_query="What are the new EU regulations affecting tech companies? Generate a LinkedIn post.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_middle_east() -> ExpectedWorkflow:
    """LinkedIn: Middle East tensions"""
    return ExpectedWorkflow(
        name="linkedin_middle_east_en",
        description="LinkedIn post about Middle East",
        user_query="What are the latest developments in Middle East tensions? Generate a LinkedIn post.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_fusion_energy() -> ExpectedWorkflow:
    """LinkedIn: Fusion energy progress"""
    return ExpectedWorkflow(
        name="linkedin_fusion_energy_en",
        description="LinkedIn post about fusion energy",
        user_query="What are the latest breakthroughs in fusion energy research? Generate a LinkedIn post.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_olympics() -> ExpectedWorkflow:
    """LinkedIn: Olympics records"""
    return ExpectedWorkflow(
        name="linkedin_olympics_en",
        description="LinkedIn post about Olympics",
        user_query="What are the most impressive Olympic records broken recently? Generate a LinkedIn post.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )


# RESEARCH ONLY TESTS (5 English)

def get_research_guinness_speed() -> ExpectedWorkflow:
    """Research: Fastest car record"""
    return ExpectedWorkflow(
        name="research_guinness_speed_en",
        description="Research about fastest car",
        user_query="Research the current Guinness World Record for the fastest car.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report"],
        expected_min_agents=3,
        expected_min_tools=4
    )

def get_research_deepest_ocean() -> ExpectedWorkflow:
    """Research: Deepest ocean point"""
    return ExpectedWorkflow(
        name="research_deepest_ocean_en",
        description="Research about deepest ocean point",
        user_query="Research the deepest point in the ocean ever explored.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report"],
        expected_min_agents=3,
        expected_min_tools=4
    )

def get_research_tallest_building() -> ExpectedWorkflow:
    """Research: Tallest building"""
    return ExpectedWorkflow(
        name="research_tallest_building_en",
        description="Research about tallest building",
        user_query="Research the current tallest building in the world.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report"],
        expected_min_agents=3,
        expected_min_tools=4
    )

def get_research_longest_flight() -> ExpectedWorkflow:
    """Research: Longest flight record"""
    return ExpectedWorkflow(
        name="research_longest_flight_en",
        description="Research about longest flight",
        user_query="Research the Guinness World Record for the longest non-stop flight.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report"],
        expected_min_agents=3,
        expected_min_tools=4
    )

def get_research_largest_telescope() -> ExpectedWorkflow:
    """Research: Largest telescope"""
    return ExpectedWorkflow(
        name="research_largest_telescope_en",
        description="Research about largest telescope",
        user_query="Research the largest telescope currently in operation.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report"],
        expected_min_agents=3,
        expected_min_tools=4
    )


# ============================================================================
# HUNGARIAN TEST DEFINITIONS (25 tests)
# ============================================================================

# BLOG POST TESTS (10 Hungarian)

def get_blog_electric_vehicles_hu() -> ExpectedWorkflow:
    """Blog: Elektromos járművek"""
    return ExpectedWorkflow(
        name="blog_electric_vehicles_hu",
        description="Blog poszt elektromos járművekről",
        user_query="Írj egy blog bejegyzést az elektromos járműtechnológia legújabb fejlesztéseiről",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_rainforests_hu() -> ExpectedWorkflow:
    """Blog: Esőerdő védelem"""
    return ExpectedWorkflow(
        name="blog_rainforests_hu",
        description="Blog poszt esőerdő védelemről",
        user_query="Írj egy blog bejegyzést a jelenlegi esőerdő-védelmi erőfeszítésekről és hatásukról",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_skyscrapers_hu() -> ExpectedWorkflow:
    """Blog: Modern felhőkarcolók"""
    return ExpectedWorkflow(
        name="blog_skyscrapers_hu",
        description="Blog poszt modern felhőkarcolókról",
        user_query="Írj egy blog bejegyzést a 2025-ben épülő legmagasabb felhőkarcolókról",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_quantum_computing_hu() -> ExpectedWorkflow:
    """Blog: Kvantumszámítógép áttörések"""
    return ExpectedWorkflow(
        name="blog_quantum_computing_hu",
        description="Blog poszt kvantumszámítógépekről",
        user_query="Írj egy blog bejegyzést a kvantumszámítógép-technológia közelmúltbeli áttöréseiről",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_tech_stocks_hu() -> ExpectedWorkflow:
    """Blog: Tech részvények teljesítménye"""
    return ExpectedWorkflow(
        name="blog_tech_stocks_hu",
        description="Blog poszt tech részvényekről",
        user_query="Írj egy blog bejegyzést a nagy technológiai részvények teljesítményéről 2025 októberében",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_climate_summit_hu() -> ExpectedWorkflow:
    """Blog: Klímaváltozás csúcs"""
    return ExpectedWorkflow(
        name="blog_climate_summit_hu",
        description="Blog poszt klímacsúcsról",
        user_query="Írj egy blog bejegyzést a legutóbbi ENSZ klímaváltozási csúcs eredményeiről",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_us_elections_hu() -> ExpectedWorkflow:
    """Blog: USA választások"""
    return ExpectedWorkflow(
        name="blog_us_elections_hu",
        description="Blog poszt USA választásokról",
        user_query="Írj egy blog bejegyzést a közelgő amerikai elnökválasztás kulcskérdéseiről",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_ukraine_conflict_hu() -> ExpectedWorkflow:
    """Blog: Ukrajna konfliktus fejlemények"""
    return ExpectedWorkflow(
        name="blog_ukraine_conflict_hu",
        description="Blog poszt Ukrajna konfliktusról",
        user_query="Írj egy blog bejegyzést az ukrán konfliktus legújabb fejleményeiről",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_mrna_vaccines_hu() -> ExpectedWorkflow:
    """Blog: mRNS vakcina innovációk"""
    return ExpectedWorkflow(
        name="blog_mrna_vaccines_hu",
        description="Blog poszt mRNS vakcinákról",
        user_query="Írj egy blog bejegyzést az mRNS vakcina technológia új alkalmazásairól",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_blog_world_cup_hu() -> ExpectedWorkflow:
    """Blog: Világbajnokság kiemelések"""
    return ExpectedWorkflow(
        name="blog_world_cup_hu",
        description="Blog poszt világbajnokságról",
        user_query="Írj egy blog bejegyzést a legutóbbi FIFA világbajnokság legemlékezetesebb pillanatairól",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_blog_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )


# LINKEDIN POST TESTS (10 Hungarian)

def get_linkedin_autonomous_cars_hu() -> ExpectedWorkflow:
    """LinkedIn: Önvezető járművek"""
    return ExpectedWorkflow(
        name="linkedin_autonomous_cars_hu",
        description="LinkedIn poszt önvezető járművekről",
        user_query="Mik az önvezető járművek szabályozásával kapcsolatos legfrissebb hírek? Készíts LinkedIn posztot.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_ocean_cleanup_hu() -> ExpectedWorkflow:
    """LinkedIn: Óceántisztítási projektek"""
    return ExpectedWorkflow(
        name="linkedin_ocean_cleanup_hu",
        description="LinkedIn poszt óceántisztításról",
        user_query="Melyek a 3 legnagyobb előrehaladást mutató óceántisztítási projekt? Készíts LinkedIn posztot.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_green_buildings_hu() -> ExpectedWorkflow:
    """LinkedIn: Zöld épület innovációk"""
    return ExpectedWorkflow(
        name="linkedin_green_buildings_hu",
        description="LinkedIn poszt zöld épületekről",
        user_query="Melyek 2025 leginnovatívabb zöld építészeti tervei? Készíts LinkedIn posztot.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_ai_healthcare_hu() -> ExpectedWorkflow:
    """LinkedIn: AI az egészségügyben"""
    return ExpectedWorkflow(
        name="linkedin_ai_healthcare_hu",
        description="LinkedIn poszt AI egészségügyről",
        user_query="Melyek az 5 legnagyobb AI áttörés az egészségügyben? Készíts LinkedIn posztot.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_ev_stocks_hu() -> ExpectedWorkflow:
    """LinkedIn: Elektromos jármű részvények"""
    return ExpectedWorkflow(
        name="linkedin_ev_stocks_hu",
        description="LinkedIn poszt EV részvényekről",
        user_query="Melyek a legjobban teljesítő elektromos jármű részvények ebben a negyedévben? Készíts LinkedIn posztot.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_energy_crisis_hu() -> ExpectedWorkflow:
    """LinkedIn: Energiaválság hírek"""
    return ExpectedWorkflow(
        name="linkedin_energy_crisis_hu",
        description="LinkedIn poszt energiaválságról",
        user_query="Készíts egy LinkedIn posztot a globális energiaválság legfrissebb fejleményeiről.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_eu_regulations_hu() -> ExpectedWorkflow:
    """LinkedIn: EU tech szabályozások"""
    return ExpectedWorkflow(
        name="linkedin_eu_regulations_hu",
        description="LinkedIn poszt EU szabályozásokról",
        user_query="Mik az új EU szabályozások, amelyek érintik a technológiai cégeket? Készíts LinkedIn posztot.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_middle_east_hu() -> ExpectedWorkflow:
    """LinkedIn: Közel-Kelet feszültségek"""
    return ExpectedWorkflow(
        name="linkedin_middle_east_hu",
        description="LinkedIn poszt Közel-Keletről",
        user_query="Mik a közel-keleti feszültségek legfrissebb fejleményei? Készíts LinkedIn posztot.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_fusion_energy_hu() -> ExpectedWorkflow:
    """LinkedIn: Fúziós energia haladás"""
    return ExpectedWorkflow(
        name="linkedin_fusion_energy_hu",
        description="LinkedIn poszt fúziós energiáról",
        user_query="Mik a legújabb áttörések a fúziós energia kutatásban? Készíts LinkedIn posztot.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )

def get_linkedin_olympics_hu() -> ExpectedWorkflow:
    """LinkedIn: Olimpiai rekordok"""
    return ExpectedWorkflow(
        name="linkedin_olympics_hu",
        description="LinkedIn poszt olimpiáról",
        user_query="Melyek a legutóbb megdöntött leglenyűgözőbb olimpiai rekordok? Készíts LinkedIn posztot.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor", "copywriter", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report", "handoff_to_subagent", "review_research_reports", "generate_linkedin_post"],
        expected_min_agents=4,
        expected_min_tools=6
    )


# RESEARCH ONLY TESTS (5 Hungarian)

def get_research_guinness_speed_hu() -> ExpectedWorkflow:
    """Research: Leggyorsabb autó rekord"""
    return ExpectedWorkflow(
        name="research_guinness_speed_hu",
        description="Kutatás a leggyorsabb autóról",
        user_query="Mi a jelenlegi Guinness világrekord a leggyorsabb autóra?",
        expected_agent_sequence=["supervisor", "researcher", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report"],
        expected_min_agents=3,
        expected_min_tools=4
    )

def get_research_deepest_ocean_hu() -> ExpectedWorkflow:
    """Research: Legmélyebb óceáni pont"""
    return ExpectedWorkflow(
        name="research_deepest_ocean_hu",
        description="Kutatás a legmélyebb óceáni pontról",
        user_query="Kutasd fel az óceán valaha felfedezett legmélyebb pontját.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report"],
        expected_min_agents=3,
        expected_min_tools=4
    )

def get_research_tallest_building_hu() -> ExpectedWorkflow:
    """Research: Legmagasabb épület"""
    return ExpectedWorkflow(
        name="research_tallest_building_hu",
        description="Kutatás a legmagasabb épületről",
        user_query="Kutasd fel a világ jelenlegi legmagasabb épületét.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report"],
        expected_min_agents=3,
        expected_min_tools=4
    )

def get_research_longest_flight_hu() -> ExpectedWorkflow:
    """Research: Leghosszabb repülés rekord"""
    return ExpectedWorkflow(
        name="research_longest_flight_hu",
        description="Kutatás a leghosszabb repülésről",
        user_query="Kutasd fel a Guinness világrekordot a leghosszabb szakadatlan repülésre.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report"],
        expected_min_agents=3,
        expected_min_tools=4
    )

def get_research_largest_telescope_hu() -> ExpectedWorkflow:
    """Research: Legnagyobb teleszkóp"""
    return ExpectedWorkflow(
        name="research_largest_telescope_hu",
        description="Kutatás a legnagyobb teleszkópról",
        user_query="Kutasd fel a jelenleg működő legnagyobb teleszkópot.",
        expected_agent_sequence=["supervisor", "researcher", "supervisor"],
        expected_tool_sequence=["handoff_to_subagent", "search_web", "extract_content_from_webpage", "generate_research_report"],
        expected_min_agents=3,
        expected_min_tools=4
    )


# ============================================================================
# WORKFLOW EXECUTOR
# ============================================================================

class WorkflowExecutor:
    """Workflow executor and monitor"""
    
    def __init__(self):
        self.monitor = WorkflowMonitor()
        self.messages_seen = []  # Track messages to extract tool calls
    
    async def execute_workflow(self, user_query: str, test_name: str, debug: bool = False) -> WorkflowMonitor:
        """
        Execute and monitor workflow WITH SUBGRAPH SUPPORT
        
        This method uses astream with subgraphs=True to track tool calls
        inside nested agents (researcher, copywriter).
        
        Args:
            user_query: User query
            test_name: Test name
            debug: Enable debug output
            
        Returns:
            WorkflowMonitor: Populated monitor
        """
        self.monitor.reset()
        self.monitor.start_time = time.time()
        
        # Create config
        config = RunnableConfig(configurable={
            "thread_id": f"test_{test_name}_{int(time.time())}",
            "recursion_limit": 50,
        })
        
        # Create supervisor state
        graph_input = SupervisorState(
            messages=[HumanMessage(content=user_query)]
        )
        
        if debug:
            print(f"[DEBUG] Starting workflow execution WITH SUBGRAPHS")
            print(f"[DEBUG] Thread ID: {config['configurable']['thread_id']}")
            print(f"[DEBUG] Query: {user_query}")
        
        # Agent contents collection (like measurement_tool.py)
        agent_contents = {
            'researcher': '',
            'copywriter': '',
            'supervisor': ''
        }
        current_ai_source = None
        current_content = ""
        
        try:
            # Use stream_mode="messages" with subgraphs=True (like measurement_tool.py)
            # This allows us to capture AI responses as they stream
            if debug:
                print(f"[DEBUG] Streaming with message mode and subgraph support...")
            
            async for chunk in supervisor_graph.astream(
                input=graph_input,
                config=config,
                stream_mode="messages",  # Changed to messages mode
                subgraphs=True  # Enable subgraph tracking
            ):
                # Chunk format: (namespace, (message_chunk, metadata))
                namespace, (message_chunk, metadata) = chunk
                
                # Detect AI message chunks and collect content
                from langchain_core.messages import AIMessageChunk
                if isinstance(message_chunk, AIMessageChunk):
                    # Determine AI source from namespace (like measurement_tool.py)
                    ai_source = None
                    if namespace:
                        namespace_str = str(namespace)
                        if "call_researcher" in namespace_str or "researcher" in namespace_str.lower():
                            ai_source = "researcher"
                        elif "call_copywriter" in namespace_str or "copywriter" in namespace_str.lower():
                            ai_source = "copywriter"
                        else:
                            ai_source = "supervisor"
                    else:
                        ai_source = "supervisor"
                    
                    # Track agent switch
                    if current_ai_source != ai_source:
                        # Save previous agent content
                        if current_content.strip() and current_ai_source:
                            if current_ai_source not in agent_contents:
                                agent_contents[current_ai_source] = ""
                            agent_contents[current_ai_source] += current_content.strip() + "\n"
                            
                            if debug:
                                print(f"   Collected {len(current_content)} chars from {current_ai_source}")
                        
                        # Log agent call
                        if ai_source:
                            self.monitor.log_agent_call(ai_source)
                            if debug:
                                print(f"   Logged agent: {ai_source}")
                        
                        # Start new agent
                        current_ai_source = ai_source
                        current_content = ""
                    
                    # Accumulate content
                    if message_chunk.content:
                        current_content += message_chunk.content
                
                # Also track tool calls from AI messages
                if hasattr(message_chunk, 'tool_calls') and message_chunk.tool_calls:
                    for tool_call in message_chunk.tool_calls:
                        if isinstance(tool_call, dict):
                            tool_name = tool_call.get("name", "")
                        else:
                            tool_name = getattr(tool_call, "name", "")
                        
                        if tool_name:
                            self.monitor.log_tool_call(tool_name)
                            if debug:
                                print(f"   Logged tool: {tool_name}")
            
            # Save last agent content
            if current_content.strip() and current_ai_source:
                if current_ai_source not in agent_contents:
                    agent_contents[current_ai_source] = ""
                agent_contents[current_ai_source] += current_content.strip() + "\n"
                if debug:
                    print(f"   Collected {len(current_content)} chars from {current_ai_source} (final)")
            
            if debug:
                print(f"\n[DEBUG] ===== CONTENT COLLECTION SUMMARY =====")
                for agent, content in agent_contents.items():
                    print(f"[DEBUG] {agent}: {len(content)} characters")
                    if content and len(content) > 100:
                        print(f"[DEBUG]   Preview: {content[:100]}...")
            
            # Create research_report from collected content (like measurement_tool.py)
            research_content = agent_contents.get('researcher', '').strip()
            if research_content:
                import re
                from datetime import datetime
                
                # Count sources (URLs)
                url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
                urls = re.findall(url_pattern, research_content)
                source_count = max(len(set(urls)), 1)
                
                # Create research_report dict
                self.monitor.research_report = {
                    'topic': user_query,
                    'report': research_content,
                    'timestamp': datetime.now().isoformat(),
                    'source_count': source_count
                }
                
                # Extract search results
                search_results = []
                for i, url in enumerate(set(urls), 1):
                    search_results.append({
                        "url": url,
                        "title": f"Source {i}",
                        "content": "Content excerpt..."
                    })
                if not search_results:
                    search_results = [
                        {"url": "https://example.com/source1", "title": "Source 1", "content": "Content..."}
                    ]
                self.monitor.search_results = search_results
                
                if debug:
                    print(f"[DEBUG] Created research_report with {len(research_content)} chars, {source_count} sources")
            
            # Store copywriter content
            copywriter_content = agent_contents.get('copywriter', '').strip()
            if copywriter_content:
                self.monitor.copywriter_content = copywriter_content
                
                # Determine content type from query
                query_lower = user_query.lower()
                if 'linkedin' in query_lower:
                    self.monitor.content_type = 'linkedin'
                else:
                    self.monitor.content_type = 'blog'
                
                if debug:
                    print(f"[DEBUG] Stored copywriter_content: {len(copywriter_content)} chars, type: {self.monitor.content_type}")
            
            if debug:
                print(f"\n[DEBUG] ===== WORKFLOW COMPLETED =====")
                print(f"[DEBUG] Total agents logged: {len(self.monitor.agent_calls)}")
                print(f"[DEBUG] Agent sequence: {self.monitor.agent_calls}")
                print(f"[DEBUG] Total tools logged: {len(self.monitor.tool_calls)}")
                print(f"[DEBUG] Tool sequence: {self.monitor.tool_calls}")
                print(f"[DEBUG] Research report: {'✓' if self.monitor.research_report else '✗'}")
                print(f"[DEBUG] Copywriter content: {'✓' if self.monitor.copywriter_content else '✗'}")
        
        except Exception as e:
            print(f" Error during workflow execution: {e}")
            if debug:
                import traceback
                print(f"[DEBUG] Full traceback:")
                traceback.print_exc()
        
        finally:
            self.monitor.end_time = time.time()
        
        return self.monitor
    
    def _extract_tools_from_output(self, node_output: Any, source: str, debug: bool):
        """
        Extract tool calls from node output
        
        Args:
            node_output: Output from a tools node
            source: Source identifier (main, researcher, copywriter, fallback)
            debug: Enable debug output
        """
        if "messages" in node_output:
            for msg in node_output["messages"]:
                # Collect messages for metrics
                self.monitor.collect_message(msg)
                
                # ToolMessage has a 'name' attribute
                if hasattr(msg, "name") and msg.name:
                    self.monitor.log_tool_call(msg.name)
                    if debug:
                        print(f"   Logged tool [{source}]: {msg.name}")
                
                # AIMessage might have tool_calls
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        if isinstance(tool_call, dict):
                            tool_name = tool_call.get("name", "")
                        else:
                            tool_name = getattr(tool_call, "name", "")
                        
                        if tool_name:
                            self.monitor.log_tool_call(tool_name)
                            if debug:
                                print(f"   Logged tool [{source}]: {tool_name} (from tool_calls)")
    
    def _extract_metrics_data(self, final_state: Any, user_query: str, debug: bool):
        """
        Extract data needed for metrics calculation from final state
        
        Args:
            final_state: Final workflow state
            user_query: Original user query
            debug: Enable debug output
        """
        try:
            if debug:
                print(f"\n[DEBUG] ===== EXTRACTING METRICS DATA =====")
                print(f"[DEBUG] final_state type: {type(final_state)}")
            
            # Get messages from state
            messages = None
            if hasattr(final_state, 'values') and 'messages' in final_state.values:
                messages = final_state.values['messages']
                if debug:
                    print(f"[DEBUG] Found {len(messages)} messages in final_state.values")
            elif isinstance(final_state, dict) and 'messages' in final_state:
                messages = final_state['messages']
                if debug:
                    print(f"[DEBUG] Found {len(messages)} messages in final_state dict")
            else:
                if debug:
                    print(f"[DEBUG] Could not find messages in final state")
                    if hasattr(final_state, 'values'):
                        print(f"[DEBUG] final_state.values keys: {list(final_state.values.keys())}")
                return
            
            if not messages:
                if debug:
                    print(f"[DEBUG] Messages list is empty!")
                return
            
            # Extract research report
            for msg in messages:
                # Collect all messages
                self.monitor.collect_message(msg)
                
                # Look for research report (ToolMessage with name='generate_research_report')
                if isinstance(msg, ToolMessage) and hasattr(msg, 'name') and msg.name == 'generate_research_report':
                    try:
                        import json
                        if debug:
                            print(f"[DEBUG] Found ToolMessage with name='generate_research_report'")
                            print(f"[DEBUG] Content type: {type(msg.content)}")
                            print(f"[DEBUG] Content preview: {str(msg.content)[:200]}...")
                        
                        # Try to parse as JSON
                        if isinstance(msg.content, str):
                            self.monitor.research_report = json.loads(msg.content)
                        elif isinstance(msg.content, dict):
                            self.monitor.research_report = msg.content
                        
                        if debug:
                            print(f"[DEBUG] Parsed research_report keys: {list(self.monitor.research_report.keys()) if self.monitor.research_report else 'None'}")
                            if self.monitor.research_report and 'report' in self.monitor.research_report:
                                report_text = self.monitor.research_report['report']
                                print(f"[DEBUG] Report text length: {len(report_text)} characters")
                                print(f"[DEBUG] Report preview: {report_text[:150]}...")
                    except Exception as e:
                        if debug:
                            print(f"[DEBUG] Failed to parse research report: {e}")
                            import traceback
                            traceback.print_exc()
                        pass
                
                # Look for search results (ToolMessage with name='search_web')
                if isinstance(msg, ToolMessage) and hasattr(msg, 'name') and msg.name == 'search_web':
                    try:
                        import json
                        if isinstance(msg.content, str):
                            search_data = json.loads(msg.content)
                        elif isinstance(msg.content, dict):
                            search_data = msg.content
                        
                        if isinstance(search_data, list):
                            self.monitor.search_results.extend(search_data)
                        elif isinstance(search_data, dict) and 'results' in search_data:
                            self.monitor.search_results.extend(search_data['results'])
                        
                        if debug:
                            print(f"[DEBUG] Found {len(self.monitor.search_results)} search results")
                    except:
                        pass
                
                # Look for copywriter output (ToolMessage with name='generate_blog_post' or 'generate_linkedin_post')
                if isinstance(msg, ToolMessage) and hasattr(msg, 'name'):
                    if msg.name == 'generate_blog_post':
                        self.monitor.copywriter_content = msg.content if isinstance(msg.content, str) else str(msg.content)
                        self.monitor.content_type = 'blog'
                        if debug:
                            print(f"[DEBUG] Found ToolMessage with name='generate_blog_post'")
                            print(f"[DEBUG] Content type: {type(msg.content)}")
                            print(f"[DEBUG] Content length: {len(self.monitor.copywriter_content)} characters")
                            print(f"[DEBUG] Content preview: {self.monitor.copywriter_content[:150]}...")
                    elif msg.name == 'generate_linkedin_post':
                        self.monitor.copywriter_content = msg.content if isinstance(msg.content, str) else str(msg.content)
                        self.monitor.content_type = 'linkedin'
                        if debug:
                            print(f"[DEBUG] Found ToolMessage with name='generate_linkedin_post'")
                            print(f"[DEBUG] Content type: {type(msg.content)}")
                            print(f"[DEBUG] Content length: {len(self.monitor.copywriter_content)} characters")
                            print(f"[DEBUG] Content preview: {self.monitor.copywriter_content[:150]}...")
            
            # Determine content type from query if not found
            if not self.monitor.content_type:
                query_lower = user_query.lower()
                if 'blog' in query_lower:
                    self.monitor.content_type = 'blog'
                elif 'linkedin' in query_lower:
                    self.monitor.content_type = 'linkedin'
            
            if debug:
                print(f"[DEBUG] Metrics data extraction completed")
                print(f"[DEBUG] - Research report: {'Found' if self.monitor.research_report else 'Not found'}")
                print(f"[DEBUG] - Search results: {len(self.monitor.search_results)} found")
                print(f"[DEBUG] - Copywriter content: {'Found' if self.monitor.copywriter_content else 'Not found'}")
                print(f"[DEBUG] - Content type: {self.monitor.content_type or 'Not determined'}")
        
        except Exception as e:
            if debug:
                print(f"[DEBUG] Error extracting metrics data: {e}")
                import traceback
                traceback.print_exc()
    
    async def execute_workflow_simple(self, user_query: str, test_name: str, debug: bool = False) -> WorkflowMonitor:
        """
        Execute workflow with simple approach - just invoke and analyze final state
        
        Args:
            user_query: User query
            test_name: Test name
            debug: Enable debug output
            
        Returns:
            WorkflowMonitor: Populated monitor
        """
        self.monitor.reset()
        self.monitor.start_time = time.time()
        
        # Create config
        config = RunnableConfig(configurable={
            "thread_id": f"test_{test_name}_{int(time.time())}",
            "recursion_limit": 50,
        })
        
        # Create supervisor state
        graph_input = SupervisorState(
            messages=[HumanMessage(content=user_query)]
        )
        
        if debug:
            print(f"[DEBUG] Starting simple workflow execution")
        
        try:
            # Simple invoke approach
            result = await supervisor_graph.ainvoke(graph_input, config)
            print (result)
            if debug:
                print(f"[DEBUG] Workflow completed")
                # The supervisor is the entry point
                self.monitor.log_agent_call("supervisor")
                if debug:
                    print(f"[DEBUG] Logged initial agent: supervisor")
                print(f"[DEBUG] Result keys: {result.keys() if isinstance(result, dict) else 'N/A'}")
            
            # Analyze messages to extract agent and tool calls
            if "messages" in result:
                for msg in result["messages"]:
                    if debug:
                        msg_type = type(msg).__name__
                        print(f"[DEBUG] Message type: {msg_type}")
                if isinstance(result, dict) and "messages" in result:
                    # Track tool calls from AI messages
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tool_call in msg.tool_calls:
                            if isinstance(tool_call, dict):
                                tool_name = tool_call.get("name", "")
                            else:
                                tool_name = getattr(tool_call, "name", "")
                            
                            if tool_name:
                                self.monitor.log_tool_call(tool_name)
                                if debug:
                                    print(f"   Found tool call: {tool_name}")
                    
                    # Track tool responses (ToolMessage)
                    if hasattr(msg, "name") and msg.name:
                        # This is a ToolMessage response
                        if not msg.name.startswith("handoff_"):  # Skip handoff logging here
                            pass  # Already logged from tool_calls
                        
                    # Detect agent from message name/content
                    if hasattr(msg, "name"):
                        if msg.name == "researcher":
                            self.monitor.log_agent_call("researcher")
                            if debug:
                                print(f"   Found agent: researcher")
                        elif msg.name == "copywriter":
                            self.monitor.log_agent_call("copywriter")
                            if debug:
                                print(f"   Found agent: copywriter")
            
            # Add supervisor calls (at least 2: start and end)
            # Based on workflow structure, supervisor is called multiple times
            # We can infer from the tool_calls pattern
            tool_count = len([t for t in self.monitor.tool_calls if t == "handoff_to_subagent"])
            supervisor_count = tool_count + 1  # +1 for initial call
            for _ in range(supervisor_count):
                self.monitor.log_agent_call("supervisor")
            
            if debug:
                print(f"[DEBUG] Added {supervisor_count} supervisor calls")
                print(f"[DEBUG] Total agents: {len(self.monitor.agent_calls)}")
                print(f"[DEBUG] Total tools: {len(self.monitor.tool_calls)}")
                print(f"[DEBUG] Agent sequence: {self.monitor.agent_calls}")
                print(f"[DEBUG] Tool sequence: {self.monitor.tool_calls}")
        
        except Exception as e:
            print(f" Error during workflow execution: {e}")
            if debug:
                import traceback
                print(f"[DEBUG] Full traceback:")
                traceback.print_exc()
        
        finally:
            self.monitor.end_time = time.time()
        
        return self.monitor


# ============================================================================
# TEST EVALUATOR
# ============================================================================

class WorkflowTestEvaluator:
    """Workflow test evaluator with integrated metrics calculation"""
    
    def __init__(self):
        self.researcher_evaluator = ResearcherEvaluator()
        self.copywriter_evaluator = CopywriterEvaluator()
        self.workflow_evaluator = WorkflowEvaluator()
    
    @staticmethod
    def calculate_sequence_accuracy(expected: List[str], actual: List[str]) -> float:
        """
        Calculate sequence accuracy (based on Levenshtein distance)
        
        Args:
            expected: Expected sequence
            actual: Actual sequence
            
        Returns:
            float: Accuracy (0.0-1.0)
        """
        if not expected and not actual:
            return 1.0
        if not expected or not actual:
            return 0.0
        
        # Levenshtein distance calculation (dynamic programming)
        m, n = len(expected), len(actual)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if expected[i-1] == actual[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        
        distance = dp[m][n]
        max_len = max(m, n)
        accuracy = 1.0 - (distance / max_len)
        
        return round(accuracy, 4)
    
    @staticmethod
    def calculate_sequence_accuracy_with_cycles(expected: List[str], actual: List[str]) -> float:
        """
        Calculate sequence accuracy allowing supervisor↔researcher cycles before copywriter
        
        This metric is more tolerant of repeated supervisor→researcher→supervisor patterns
        that occur before the copywriter is called. These cycles are normal workflow behavior.
        However, if there are more than 5 cycles, a 0.1 penalty is applied.
        
        Args:
            expected: Expected sequence
            actual: Actual sequence
            
        Returns:
            float: Accuracy (0.0-1.0), with 0.1 penalty if >5 cycles
        """
        if not expected and not actual:
            return 1.0
        if not expected or not actual:
            return 0.0
        
        # Find copywriter position in actual sequence
        copywriter_pos = None
        for i, agent in enumerate(actual):
            if agent == "copywriter":
                copywriter_pos = i
                break
        
        # Count supervisor↔researcher cycles before copywriter
        cycle_count = 0
        
        # Split sequences at copywriter
        if copywriter_pos is not None:
            # Pre-copywriter: allow supervisor↔researcher cycles
            actual_pre = actual[:copywriter_pos]
            actual_post = actual[copywriter_pos:]
            
            # Remove consecutive duplicates from pre-copywriter sequence
            actual_pre_clean = []
            if actual_pre:
                actual_pre_clean = [actual_pre[0]]
                for agent in actual_pre[1:]:
                    if agent != actual_pre_clean[-1]:
                        actual_pre_clean.append(agent)
            
            # Count supervisor→researcher→supervisor cycles in cleaned pre-copywriter
            i = 0
            while i < len(actual_pre_clean) - 2:
                if (actual_pre_clean[i] == "supervisor" and
                    actual_pre_clean[i + 1] == "researcher" and
                    actual_pre_clean[i + 2] == "supervisor"):
                    cycle_count += 1
                    i += 2  # Skip to next potential cycle
                else:
                    i += 1
            
            # Reconstruct actual sequence with cleaned pre-copywriter part
            actual_clean = actual_pre_clean + actual_post
        else:
            # No copywriter found, just remove consecutive duplicates
            actual_clean = []
            if actual:
                actual_clean = [actual[0]]
                for agent in actual[1:]:
                    if agent != actual_clean[-1]:
                        actual_clean.append(agent)
        
        # Now calculate Levenshtein distance on cleaned sequence
        m, n = len(expected), len(actual_clean)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if expected[i-1] == actual_clean[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        
        distance = dp[m][n]
        max_len = max(m, n)
        accuracy = 1.0 - (distance / max_len)
        
        # Apply penalty if more than 5 cycles
        if cycle_count > 5:
            accuracy = max(0.0, accuracy - 0.1)
        
        return round(accuracy, 4)
    
    @staticmethod
    def calculate_tool_sequence_accuracy_with_cycles(expected: List[str], actual: List[str]) -> float:
        """
        Calculate tool sequence accuracy allowing consecutive duplicate tool calls
        
        This metric is tolerant of repeated tool calls (e.g., web_search called multiple times
        consecutively). These repeated calls are normal workflow behavior.
        
        Args:
            expected: Expected sequence
            actual: Actual sequence
            
        Returns:
            float: Accuracy (0.0-1.0)
        """
        if not expected and not actual:
            return 1.0
        if not expected or not actual:
            return 0.0
        
        # Remove consecutive duplicates from actual sequence
        actual_clean = []
        if actual:
            actual_clean = [actual[0]]
            for tool in actual[1:]:
                if tool != actual_clean[-1]:
                    actual_clean.append(tool)
        
        # Calculate Levenshtein distance on cleaned sequence
        m, n = len(expected), len(actual_clean)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if expected[i-1] == actual_clean[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        
        distance = dp[m][n]
        max_len = max(m, n)
        accuracy = 1.0 - (distance / max_len)
        
        return round(accuracy, 4)
    
    @staticmethod
    def find_missing_and_extra(expected: List[str], actual: List[str]) -> tuple:
        """
        Find missing and extra elements
        
        Returns:
            tuple: (missing, extra)
        """
        expected_set = set(expected)
        actual_set = set(actual)
        
        missing = list(expected_set - actual_set)
        extra = list(actual_set - expected_set)
        
        return missing, extra
    
    async def evaluate_test(
        self, 
        expected: ExpectedWorkflow, 
        monitor: WorkflowMonitor
    ) -> WorkflowTestResult:
        """
        Evaluate test with integrated metrics
        
        Args:
            expected: Expected workflow
            monitor: Populated monitor
            
        Returns:
            WorkflowTestResult: Evaluation result with all metrics
        """
        errors = []
        
        # ============ WORKFLOW SEQUENCE METRICS ============
        print(f"\n[DEBUG] ===== WORKFLOW SEQUENCE EVALUATION =====")
        
        # Agent metrics (full sequence with cycle tolerance)
        print(f"\n[DEBUG] AGENT METRICS:")
        print(f"[DEBUG] Expected sequence: {expected.expected_agent_sequence}")
        print(f"[DEBUG] Actual FULL sequence (all calls): {monitor.agent_calls}")
        
        agent_accuracy = self.calculate_sequence_accuracy_with_cycles(
            expected.expected_agent_sequence,
            monitor.agent_calls
        )
        print(f"[DEBUG] Full sequence accuracy (with cycle tolerance): {agent_accuracy:.2%}")
        
        agent_count_match = len(monitor.agent_calls) >= expected.expected_min_agents
        missing_agents, extra_agents = self.find_missing_and_extra(
            expected.expected_agent_sequence,
            monitor.agent_calls
        )
        
        # Unique agent sequence metrics (consecutive duplicates removed)
        actual_agents_unique = monitor.get_unique_agent_sequence()
        print(f"[DEBUG] Actual UNIQUE sequence (duplicates & cycles removed): {actual_agents_unique}")
        
        agent_unique_accuracy = self.calculate_sequence_accuracy(
            expected.expected_agent_sequence,
            actual_agents_unique
        )
        print(f"[DEBUG] Unique sequence accuracy: {agent_unique_accuracy:.2%}")
        
        # Tool metrics (full sequence with cycle tolerance)
        print(f"\n[DEBUG] TOOL METRICS:")
        print(f"[DEBUG] Expected sequence: {expected.expected_tool_sequence}")
        print(f"[DEBUG] Actual FULL sequence (all calls): {monitor.tool_calls}")
        
        tool_accuracy = self.calculate_tool_sequence_accuracy_with_cycles(
            expected.expected_tool_sequence,
            monitor.tool_calls
        )
        print(f"[DEBUG] Full sequence accuracy (with cycle tolerance): {tool_accuracy:.2%}")
        
        tool_count_match = len(monitor.tool_calls) >= expected.expected_min_tools
        missing_tools, extra_tools = self.find_missing_and_extra(
            expected.expected_tool_sequence,
            monitor.tool_calls
        )
        
        # Unique tool sequence metrics (consecutive duplicates removed)
        actual_tools_unique = monitor.get_unique_tool_sequence()
        print(f"[DEBUG] Actual UNIQUE sequence (consecutive duplicates removed): {actual_tools_unique}")
        
        tool_unique_accuracy = self.calculate_sequence_accuracy(
            expected.expected_tool_sequence,
            actual_tools_unique
        )
        print(f"[DEBUG] Unique sequence accuracy: {tool_unique_accuracy:.2%}")
        
        # ============ RESEARCHER METRICS ============
        researcher_metrics = None
        print(f"\n[DEBUG] Evaluating researcher metrics...")
        print(f"[DEBUG] - research_report available: {monitor.research_report is not None}")
        print(f"\nResearch Report first 200 characters preview:\n{monitor.research_report['report'][:200] if isinstance(monitor.research_report, dict) and 'report' in monitor.research_report else 'No report available'}")
        if monitor.research_report:
            print(f"[DEBUG] - research_report type: {type(monitor.research_report)}")
            print(f"[DEBUG] - research_report keys: {list(monitor.research_report.keys()) if isinstance(monitor.research_report, dict) else 'Not a dict'}")
            if isinstance(monitor.research_report, dict) and 'report' in monitor.research_report:
                print(f"[DEBUG] - report text length: {len(monitor.research_report['report'])} characters")
        print(f"[DEBUG] - search_results count: {len(monitor.search_results) if monitor.search_results else 0}")
        
        if monitor.research_report:
            try:
                # Use empty list if no search results available
                search_results = monitor.search_results if monitor.search_results else []
                
                print(f"[DEBUG] Calling researcher_evaluator.evaluate_research_report()...")
                researcher_metrics = self.researcher_evaluator.evaluate_research_report(
                    research_report=monitor.research_report,
                    original_query=expected.user_query,
                    search_results=search_results
                )
                print(f"[DEBUG] Researcher metrics calculated successfully!")
                print(f"[DEBUG] - Overall score: {researcher_metrics.overall_score:.2f}")
                
                if not monitor.search_results:
                    errors.append("Researcher metrics: search_results not available (using empty list)")
            except Exception as e:
                print(f"[DEBUG] Researcher metrics calculation failed: {e}")
                import traceback
                traceback.print_exc()
                errors.append(f"Researcher metrics calculation failed: {e}")
        else:
            print(f"[DEBUG] Skipping researcher metrics - no research_report found")
            errors.append("Researcher metrics: research_report not found in workflow output")
        
        # ============ COPYWRITER METRICS ============
        copywriter_metrics = None
        print(f"\n[DEBUG] Evaluating copywriter metrics...")
        print(f"[DEBUG] - copywriter_content available: {monitor.copywriter_content is not None}")
        if monitor.copywriter_content:
            print(f"[DEBUG] - copywriter_content type: {type(monitor.copywriter_content)}")
            print(f"[DEBUG] - copywriter_content length: {len(monitor.copywriter_content)} characters")
            print(f"[DEBUG] - content_type: {monitor.content_type}")
        
        if monitor.copywriter_content:
            try:
                # Use research report if available, empty list otherwise
                research_reports = [monitor.research_report] if monitor.research_report else []
                
                print(f"[DEBUG] Calling copywriter_evaluator.evaluate_content()...")
                copywriter_metrics = self.copywriter_evaluator.evaluate_content(
                    content=monitor.copywriter_content,
                    content_type=monitor.content_type or 'blog',
                    research_reports=research_reports,
                    title=""  # Fixed: parameter name is 'title', not 'content_title'
                )
                print(f"[DEBUG] Copywriter metrics calculated successfully!")
                print(f"[DEBUG] - Overall score: {copywriter_metrics.overall_score:.2f}")
                
                if not monitor.research_report:
                    errors.append("Copywriter metrics: research_report not available (using empty list)")
            except Exception as e:
                print(f"[DEBUG] Copywriter metrics calculation failed: {e}")
                import traceback
                traceback.print_exc()
                errors.append(f"Copywriter metrics calculation failed: {e}")
        else:
            print(f"[DEBUG] Skipping copywriter metrics - no copywriter_content found")
            errors.append("Copywriter metrics: copywriter_content not found in workflow output")
        
        # ============ WORKFLOW METRICS ============
        workflow_metrics = None
        print(f"\n[DEBUG] Evaluating workflow metrics...")
        print(f"[DEBUG] - research_report available: {monitor.research_report is not None}")
        print(f"[DEBUG] - search_results count: {len(monitor.search_results) if monitor.search_results else 0}")
        print(f"[DEBUG] - copywriter_content available: {monitor.copywriter_content is not None}")
        
        if monitor.research_report:
            try:
                # Use empty list if no search results available
                search_results = monitor.search_results if monitor.search_results else []
                
                print(f"[DEBUG] Calling workflow_evaluator.evaluate_full_workflow()...")
                workflow_metrics = await self.workflow_evaluator.evaluate_full_workflow(
                    session_id=f"test_{expected.name}_{int(time.time())}",
                    original_query=expected.user_query,
                    research_report=monitor.research_report,
                    search_results=search_results,
                    copywriter_content=monitor.copywriter_content,
                    content_type=monitor.content_type or 'blog',
                    content_title="",
                    execution_time=monitor.get_execution_time()
                )
                print(f"[DEBUG] Workflow metrics calculated successfully!")
                print(f"[DEBUG] - End-to-end quality: {workflow_metrics.end_to_end_quality:.2f}")
                print(f"[DEBUG] - Workflow coherence: {workflow_metrics.workflow_coherence:.2f}")
                
                if not monitor.search_results:
                    errors.append("Workflow metrics: search_results not available (using empty list)")
            except Exception as e:
                print(f"[DEBUG] Workflow metrics calculation failed: {e}")
                import traceback
                traceback.print_exc()
                errors.append(f"Workflow metrics calculation failed: {e}")
        else:
            print(f"[DEBUG] Skipping workflow metrics - no research_report found")
            errors.append("Workflow metrics: research_report not found in workflow output")
        
        # ============ OVERALL ACCURACY CALCULATION ============
        # Calculate overall accuracy (using unique sequences for cleaner view)
        researcher_score = researcher_metrics.overall_score if researcher_metrics else 0.0
        copywriter_score = copywriter_metrics.overall_score if copywriter_metrics else 0.0
        overall_accuracy = (agent_unique_accuracy + tool_unique_accuracy + researcher_score + copywriter_score) / 4.0
        
        # Workflow correctness (using unique sequences)
        workflow_correct = (
            agent_unique_accuracy >= 0.7 and 
            tool_unique_accuracy >= 0.7 and
            agent_count_match and
            tool_count_match
        )
        
        # Collect errors
        if agent_accuracy < 0.7:
            errors.append(f"Agent sequence accuracy is low: {agent_accuracy:.2f}")
        if tool_accuracy < 0.7:
            errors.append(f"Tool sequence accuracy is low: {tool_accuracy:.2f}")
        if not agent_count_match:
            errors.append(f"Insufficient agent calls: {len(monitor.agent_calls)} < {expected.expected_min_agents}")
        if not tool_count_match:
            errors.append(f"Insufficient tool calls: {len(monitor.tool_calls)} < {expected.expected_min_tools}")
        
        return WorkflowTestResult(
            test_name=expected.name,
            success=workflow_correct,
            execution_time=monitor.get_execution_time(),
            expected_agents=expected.expected_agent_sequence,
            actual_agents=monitor.agent_calls,
            agent_accuracy=agent_accuracy,
            agent_count_match=agent_count_match,
            actual_agents_unique=actual_agents_unique,
            agent_unique_accuracy=agent_unique_accuracy,
            expected_tools=expected.expected_tool_sequence,
            actual_tools=monitor.tool_calls,
            tool_accuracy=tool_accuracy,
            tool_count_match=tool_count_match,
            actual_tools_unique=actual_tools_unique,
            tool_unique_accuracy=tool_unique_accuracy,
            overall_accuracy=overall_accuracy,
            workflow_correct=workflow_correct,
            researcher_metrics=researcher_metrics,
            copywriter_metrics=copywriter_metrics,
            workflow_metrics=workflow_metrics,
            missing_agents=missing_agents,
            extra_agents=extra_agents,
            missing_tools=missing_tools,
            extra_tools=extra_tools,
            errors=errors
        )


# ============================================================================
# TEST RUNNERS
# ============================================================================

def save_test_results_to_json(result: WorkflowTestResult, results_dir: str = "evaluation_results"):
    """
    Save test results to JSON file with all workflow metrics
    
    Args:
        result: Test result to save
        results_dir: Directory to save results
    """
    results_path = Path(results_dir)
    results_path.mkdir(exist_ok=True)
    
    # Create comprehensive data structure
    result_data = {
        "session_id": result.test_name,
        "timestamp": datetime.now().isoformat(),
        "query": "Unit test query",  # Would need to be passed from test_def
        "test_name": result.test_name,
        "success": result.success,
        "execution_time": result.execution_time,
        
        # Workflow sequence metrics
        "workflow_metrics": {
            "overall_accuracy": result.overall_accuracy,
            "workflow_correct": result.workflow_correct,
            
            "agent_metrics": {
                "expected_sequence": result.expected_agents,
                "actual_sequence": result.actual_agents,
                "actual_unique_sequence": result.actual_agents_unique,
                "full_sequence_accuracy": result.agent_accuracy,
                "unique_sequence_accuracy": result.agent_unique_accuracy,
                "count_match": result.agent_count_match,
                "expected_count": len(result.expected_agents),
                "actual_count": len(result.actual_agents),
                "missing_agents": result.missing_agents,
                "extra_agents": result.extra_agents
            },
            
            "tool_metrics": {
                "expected_sequence": result.expected_tools,
                "actual_sequence": result.actual_tools,
                "actual_unique_sequence": result.actual_tools_unique,
                "full_sequence_accuracy": result.tool_accuracy,
                "unique_sequence_accuracy": result.tool_unique_accuracy,
                "count_match": result.tool_count_match,
                "expected_count": len(result.expected_tools),
                "actual_count": len(result.actual_tools),
                "missing_tools": result.missing_tools,
                "extra_tools": result.extra_tools
            }
        },
        
        # Researcher metrics
        "researcher_metrics": asdict(result.researcher_metrics) if result.researcher_metrics else None,
        
        # Copywriter metrics
        "copywriter_metrics": asdict(result.copywriter_metrics) if result.copywriter_metrics else None,
        
        # Workflow evaluator metrics
        "workflow_evaluator_metrics": {
            "workflow_coherence": result.workflow_metrics.workflow_coherence if result.workflow_metrics else None,
            "end_to_end_quality": result.workflow_metrics.end_to_end_quality if result.workflow_metrics else None
        } if result.workflow_metrics else None,
        
        # Errors
        "errors": result.errors
    }
    
    # Save JSON
    json_file = results_path / f"test_{result.test_name}_{int(time.time())}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    
    print(f"Results saved to: {json_file}")


def save_metrics_evaluation_log(
    result: WorkflowTestResult, 
    user_query: str,
    monitor: WorkflowMonitor,
    results_dir: str = "evaluation_results"
):
    """
    Save detailed metrics evaluation log to Markdown file
    
    This creates a human-readable log showing:
    - The full texts used for Researcher metrics calculation
    - The full texts used for Copywriter metrics calculation
    - All metric scores and their breakdowns
    
    Args:
        result: Test result with all metrics
        user_query: Original user query
        monitor: Monitor with collected data
        results_dir: Directory to save results
    """
    results_path = Path(results_dir)
    results_path.mkdir(exist_ok=True)
    
    # Create timestamped log file name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = results_path / f"metrics_evaluation_log_{result.test_name}_{timestamp}.md"
    
    with open(log_file, 'w', encoding='utf-8') as f:
        # Header
        f.write(f"# Metrics Evaluation Log\n\n")
        f.write(f"**Test Name:** {result.test_name}\n\n")
        f.write(f"**Timestamp:** {datetime.now().isoformat()}\n\n")
        f.write(f"**Query:** {user_query}\n\n")
        f.write(f"**Execution Time:** {result.execution_time:.2f}s\n\n")
        f.write(f"**Overall Accuracy:** {result.overall_accuracy:.2%}\n\n")
        f.write("---\n\n")
        
        # ========== RESEARCHER METRICS SECTION ==========
        f.write("##Researcher Agent Metrics Evaluation\n\n")
        
        if result.researcher_metrics:
            rm = result.researcher_metrics
            
            # Metrics Summary
            f.write("### Metrics Summary\n\n")
            f.write(f"- **Overall Score:** {rm.overall_score:.2%}\n")
            f.write(f"- **Relevance:** {rm.relevance_score:.2%}\n")
            f.write(f"- **Completeness:** {rm.completeness_score:.2%}\n")
            f.write(f"- **Source Quality:** {rm.source_quality_score:.2%}\n")
            f.write(f"- **Citation Accuracy:** {rm.citation_accuracy:.2%}\n")
            f.write(f"- **Source Diversity:** {rm.source_diversity:.2%}\n")
            f.write(f"- **Extracted Query:** {rm.extracted_query}\n\n")
            
            # Research Report Content
            f.write("### Research Report (Full Text)\n\n")
            if monitor.research_report:
                report_text = monitor.research_report.get('report', 'N/A')
                f.write("```\n")
                f.write(report_text)
                f.write("\n```\n\n")
                
                # Research Report Metadata
                f.write("### Research Report Metadata\n\n")
                f.write(f"- **Topic:** {monitor.research_report.get('topic', 'N/A')}\n")
                f.write(f"- **Source Count:** {monitor.research_report.get('source_count', 0)}\n")
                f.write(f"- **Timestamp:** {monitor.research_report.get('timestamp', 'N/A')}\n\n")
            else:
                f.write("*No research report available*\n\n")
            
            # Search Results
            f.write("### Search Results\n\n")
            if monitor.search_results:
                for i, result_item in enumerate(monitor.search_results, 1):
                    f.write(f"#### Source {i}\n\n")
                    f.write(f"- **URL:** {result_item.get('url', 'N/A')}\n")
                    f.write(f"- **Title:** {result_item.get('title', 'N/A')}\n")
                    f.write(f"- **Content:** {result_item.get('content', 'N/A')}\n\n")
            else:
                f.write("*No search results available*\n\n")
            
            # Evaluation Details
            if hasattr(rm, 'evaluation_details') and rm.evaluation_details:
                f.write("### Detailed Evaluation Breakdown\n\n")
                for key, value in rm.evaluation_details.items():
                    f.write(f"- **{key}:** {value}\n")
                f.write("\n")
        else:
            f.write("** Researcher metrics not available**\n\n")
            f.write("*Check errors section for details*\n\n")
        
        f.write("---\n\n")
        
        # ========== COPYWRITER METRICS SECTION ==========
        f.write("##  Copywriter Agent Metrics Evaluation\n\n")
        
        if result.copywriter_metrics:
            cm = result.copywriter_metrics
            
            # Metrics Summary
            f.write("### Metrics Summary\n\n")
            f.write(f"- **Overall Score:** {cm.overall_score:.2%}\n")
            f.write(f"- **Research Utilization:** {cm.research_utilization:.2%}\n")
            f.write(f"- **Content Coherence:** {cm.content_coherence:.2%}\n")
            f.write(f"- **Writing Quality:** {cm.writing_quality:.2%}\n")
            f.write(f"- **Readability:** {cm.readability_score:.2%}\n")
            f.write(f"- **Engagement Potential:** {cm.engagement_potential:.2%}\n")
            f.write(f"- **Format Compliance:** {cm.format_compliance:.2%}\n\n")
            
            # Content Type and Title
            f.write("### Content Details\n\n")
            f.write(f"- **Content Type:** {monitor.content_type or 'N/A'}\n")
            f.write(f"- **Content Title:** {monitor.content_title or 'N/A'}\n\n")
            
            # Generated Content (Full Text)
            f.write("### Generated Content (Full Text)\n\n")
            if monitor.copywriter_content:
                f.write("```\n")
                f.write(monitor.copywriter_content)
                f.write("\n```\n\n")
            else:
                f.write("*No copywriter content available*\n\n")
            
            # Research Reports Used
            f.write("### Research Reports Used for Evaluation\n\n")
            if monitor.research_report:
                # Check if research_report is a list or single report
                if isinstance(monitor.research_report, list):
                    for i, report in enumerate(monitor.research_report, 1):
                        f.write(f"#### Research Report #{i}\n\n")
                        f.write("```\n")
                        if isinstance(report, dict):
                            f.write(report.get('report', str(report)))
                        else:
                            f.write(str(report))
                        f.write("\n```\n\n")
                else:
                    f.write("#### Research Report #1\n\n")
                    f.write("```\n")
                    f.write(monitor.research_report.get('report', 'N/A'))
                    f.write("\n```\n\n")
            else:
                f.write("*No research reports used*\n\n")
            
            # Evaluation Details
            if hasattr(cm, 'evaluation_details') and cm.evaluation_details:
                f.write("### Detailed Evaluation Breakdown\n\n")
                for key, value in cm.evaluation_details.items():
                    f.write(f"- **{key}:** {value}\n")
                f.write("\n")
        else:
            f.write("** Copywriter metrics not available**\n\n")
            f.write("*Check errors section for details*\n\n")
        
        f.write("---\n\n")
        
        # ========== WORKFLOW METRICS SECTION ==========
        f.write("##  Workflow Evaluator Metrics\n\n")
        
        if result.workflow_metrics:
            wm = result.workflow_metrics
            f.write(f"- **Workflow Coherence:** {wm.workflow_coherence:.2%}\n")
            f.write(f"- **End-to-End Quality:** {wm.end_to_end_quality:.2%}\n\n")
        else:
            f.write("** Workflow metrics not available**\n\n")
        
        f.write("---\n\n")
        
        # ========== ERRORS SECTION ==========
        f.write("##  Errors and Warnings\n\n")
        
        if result.errors:
            for i, error in enumerate(result.errors, 1):
                f.write(f"{i}. {error}\n")
            f.write("\n")
        else:
            f.write(" **No errors - all metrics calculated successfully**\n\n")
        
        # ========== AGENT/TOOL SEQUENCES ==========
        f.write("---\n\n")
        f.write("## Agent and Tool Sequences\n\n")
        
        f.write("### Agent Calls\n\n")
        f.write(f"- **Expected:** {' → '.join(result.expected_agents)}\n")
        f.write(f"- **Actual (Full):** {' → '.join(result.actual_agents)}\n")
        f.write(f"- **Actual (Unique):** {' → '.join(result.actual_agents_unique)}\n")
        f.write(f"- **Full Accuracy:** {result.agent_accuracy:.2%}\n")
        f.write(f"- **Unique Accuracy:** {result.agent_unique_accuracy:.2%}\n\n")
        
        f.write("### Tool Calls\n\n")
        f.write(f"- **Expected:** {' → '.join(result.expected_tools)}\n")
        f.write(f"- **Actual (Full):** {' → '.join(result.actual_tools)}\n")
        f.write(f"- **Actual (Unique):** {' → '.join(result.actual_tools_unique)}\n")
        f.write(f"- **Full Accuracy:** {result.tool_accuracy:.2%}\n")
        f.write(f"- **Unique Accuracy:** {result.tool_unique_accuracy:.2%}\n\n")
        
        # Footer
        f.write("---\n\n")
        f.write(f"*Log generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")
    
    print(f" Metrics evaluation log saved to: {log_file}")


def save_test_results_to_csv(result: WorkflowTestResult, user_query: str, results_dir: str = "evaluation_results"):
    """
    Save test results to comprehensive CSV summary file with all details
    
    Args:
        result: Test result to save
        user_query: Original user query
        results_dir: Directory to save results
    """
    results_path = Path(results_dir)
    results_path.mkdir(exist_ok=True)
    
    csv_file = results_path / "workflow_tests_complete.csv"
    
    # Prepare comprehensive summary data
    summary_data = {
        'timestamp': datetime.now().isoformat(),
        'test_name': result.test_name,
        'query': user_query,
        'success': result.success,
        'execution_time': result.execution_time,
        
        # Workflow sequence metrics
        'overall_accuracy': result.overall_accuracy,
        'workflow_correct': result.workflow_correct,
        
        # Agent metrics - Full sequence
        'agent_full_accuracy': result.agent_accuracy,
        'agent_count_match': result.agent_count_match,
        'expected_agent_count': len(result.expected_agents),
        'actual_agent_count': len(result.actual_agents),
        'expected_agent_sequence': ' → '.join(result.expected_agents),
        'actual_agent_sequence_full': ' → '.join(result.actual_agents),
        
        # Agent metrics - Unique sequence
        'agent_unique_accuracy': result.agent_unique_accuracy,
        'actual_agent_unique_count': len(result.actual_agents_unique),
        'actual_agent_sequence_unique': ' → '.join(result.actual_agents_unique),
        
        # Tool metrics - Full sequence
        'tool_full_accuracy': result.tool_accuracy,
        'tool_count_match': result.tool_count_match,
        'expected_tool_count': len(result.expected_tools),
        'actual_tool_count': len(result.actual_tools),
        'expected_tool_sequence': ' → '.join(result.expected_tools),
        'actual_tool_sequence_full': ' → '.join(result.actual_tools),
        
        # Tool metrics - Unique sequence
        'tool_unique_accuracy': result.tool_unique_accuracy,
        'actual_tool_unique_count': len(result.actual_tools_unique),
        'actual_tool_sequence_unique': ' → '.join(result.actual_tools_unique),
        
        # Researcher metrics (detailed)
        'researcher_overall_score': result.researcher_metrics.overall_score if result.researcher_metrics else None,
        'researcher_relevance': result.researcher_metrics.relevance_score if result.researcher_metrics else None,
        'researcher_completeness': result.researcher_metrics.completeness_score if result.researcher_metrics else None,
        'researcher_source_quality': result.researcher_metrics.source_quality_score if result.researcher_metrics else None,
        'researcher_citation_accuracy': result.researcher_metrics.citation_accuracy if result.researcher_metrics else None,
        'researcher_source_diversity': result.researcher_metrics.source_diversity if result.researcher_metrics else None,
        'researcher_extracted_query': result.researcher_metrics.extracted_query if result.researcher_metrics else None,
        
        # Copywriter metrics (detailed)
        'copywriter_overall_score': result.copywriter_metrics.overall_score if result.copywriter_metrics else None,
        'copywriter_research_utilization': result.copywriter_metrics.research_utilization if result.copywriter_metrics else None,
        'copywriter_content_coherence': result.copywriter_metrics.content_coherence if result.copywriter_metrics else None,
        'copywriter_writing_quality': result.copywriter_metrics.writing_quality if result.copywriter_metrics else None,
        'copywriter_readability': result.copywriter_metrics.readability_score if result.copywriter_metrics else None,
        'copywriter_engagement': result.copywriter_metrics.engagement_potential if result.copywriter_metrics else None,
        'copywriter_format_compliance': result.copywriter_metrics.format_compliance if result.copywriter_metrics else None,
        
        # Workflow evaluator metrics
        'workflow_coherence': result.workflow_metrics.workflow_coherence if result.workflow_metrics else None,
        'end_to_end_quality': result.workflow_metrics.end_to_end_quality if result.workflow_metrics else None,
        
        # Additional details
        'missing_agents': ', '.join(result.missing_agents) if result.missing_agents else '',
        'extra_agents': ', '.join(result.extra_agents) if result.extra_agents else '',
        'missing_tools': ', '.join(result.missing_tools) if result.missing_tools else '',
        'extra_tools': ', '.join(result.extra_tools) if result.extra_tools else '',
        'error_count': len(result.errors),
        'errors': ' | '.join(result.errors) if result.errors else ''
    }
    
    # Save to CSV
    df = pd.DataFrame([summary_data])
    if csv_file.exists():
        df.to_csv(csv_file, mode='a', header=False, index=False)
    else:
        df.to_csv(csv_file, index=False)
    
    print(f"Complete test results saved to: {csv_file}")


async def run_single_test(test_def: ExpectedWorkflow, debug: bool = True, save_results: bool = True) -> WorkflowTestResult:
    """
    Run single test with integrated metrics with 30-minute timeout
    
    Args:
        test_def: Test definition
        debug: Enable debug output
        save_results: Save results to JSON and CSV files
        
    Returns:
        WorkflowTestResult: Test result with all metrics
    """
    executor = WorkflowExecutor()
    evaluator = WorkflowTestEvaluator()
    
    print(f"\n Running test: {test_def.name}")
    print(f" Description: {test_def.description}")
    print(f" Query: {test_def.user_query}")
    print("─" * 60)
    
    try:
        # Execute workflow with 5
        # 
        # 
        # 
        # 0-minute timeout
        monitor = await asyncio.wait_for(
            executor.execute_workflow(test_def.user_query, test_def.name, debug=debug),
            timeout=3000  # 50 minutes in seconds
        )
        
        # Print captured content info
        print(f"\nCaptured workflow data:")
        print(f"   Agent calls: {len(monitor.agent_calls)}")
        print(f"   Tool calls: {len(monitor.tool_calls)}")
        print(f"   Messages collected: {len(monitor.messages)}")
        print(f"   Research report: {'✓ Yes' if monitor.research_report else '✗ No'}")
        print(f"   Copywriter content: {'✓ Yes' if monitor.copywriter_content else '✗ No'}")
        print(f"   Search results: {len(monitor.search_results)} sources")
        print("─" * 60)
        
        # Evaluate result with all metrics
        result = await evaluator.evaluate_test(test_def, monitor)
        
        # Save results if requested
        if save_results:
            save_test_results_to_json(result)
            save_test_results_to_csv(result, test_def.user_query)
            save_metrics_evaluation_log(result, test_def.user_query, monitor)
        
        return result
        
    except asyncio.TimeoutError:
        # Timeout occurred - log and continue with next test
        print(f"\n[TIMEOUT] Test '{test_def.name}' exceeded 30-minute timeout")
        print("Logging timeout result and continuing with next test...")
        
        # Create a failed test result
        result = WorkflowTestResult(
            test_name=test_def.name,
            success=False,
            execution_time=1800.0,  # 30 minutes
            expected_agents=test_def.expected_agent_sequence,
            actual_agents=[],
            agent_accuracy=0.0,
            agent_count_match=False,
            actual_agents_unique=[],
            agent_unique_accuracy=0.0,
            expected_tools=test_def.expected_tool_sequence,
            actual_tools=[],
            tool_accuracy=0.0,
            tool_count_match=False,
            actual_tools_unique=[],
            tool_unique_accuracy=0.0,
            overall_accuracy=0.0,
            workflow_correct=False,
            researcher_metrics=None,
            copywriter_metrics=None,
            workflow_metrics=None,
            missing_agents=test_def.expected_agent_sequence,
            extra_agents=[],
            missing_tools=test_def.expected_tool_sequence,
            extra_tools=[],
            errors=["Test execution exceeded 30-minute timeout"]
        )
        
        # Save timeout result
        if save_results:
            save_test_results_to_json(result)
            save_test_results_to_csv(result, test_def.user_query)
        
        return result
        
    except RecursionError as e:
        # Recursion limit exceeded - log and continue
        print(f"\n [RECURSION ERROR] Test '{test_def.name}' hit recursion limit")
        print("Logging error result and continuing with next test...")
        
        # Create a failed test result
        result = WorkflowTestResult(
            test_name=test_def.name,
            success=False,
            execution_time=0.0,
            expected_agents=test_def.expected_agent_sequence,
            actual_agents=[],
            agent_accuracy=0.0,
            agent_count_match=False,
            actual_agents_unique=[],
            agent_unique_accuracy=0.0,
            expected_tools=test_def.expected_tool_sequence,
            actual_tools=[],
            tool_accuracy=0.0,
            tool_count_match=False,
            actual_tools_unique=[],
            tool_unique_accuracy=0.0,
            overall_accuracy=0.0,
            workflow_correct=False,
            researcher_metrics=None,
            copywriter_metrics=None,
            workflow_metrics=None,
            missing_agents=test_def.expected_agent_sequence,
            extra_agents=[],
            missing_tools=test_def.expected_tool_sequence,
            extra_tools=[],
            errors=[f"Recursion limit exceeded: {str(e)}"]
        )
        
        # Save error result
        if save_results:
            save_test_results_to_json(result)
            save_test_results_to_csv(result, test_def.user_query)
        
        return result


async def run_all_tests(save_results: bool = True) -> List[WorkflowTestResult]:
    """
    Run all tests (53 tests total: 3 original + 25 English + 25 Hungarian)
    
    Args:
        save_results: Save results to JSON and CSV files
    
    Returns:
        List[WorkflowTestResult]: All test results
    """
    tests = [
        # Original tests
        # get_blog_post_test(),
        # get_linkedin_post_test(),
        get_research_only_test(),
        
        # # English tests (25)
        # # Blog posts (10)
        # get_blog_electric_vehicles(),
        # get_blog_rainforests(),
        # get_blog_skyscrapers(),
        # get_blog_quantum_computing(),
        # get_blog_tech_stocks(),
        # get_blog_climate_summit(),
        # get_blog_us_elections(),
        # get_blog_ukraine_conflict(),
        # get_blog_mrna_vaccines(),
        # get_blog_world_cup(),
        
        # LinkedIn posts (10)
        # get_linkedin_autonomous_cars(),
        get_linkedin_ocean_cleanup(),
        # get_linkedin_green_buildings(),
        # get_linkedin_ai_healthcare(),
        # get_linkedin_ev_stocks(),
        # get_linkedin_energy_crisis(),
        # get_linkedin_eu_regulations(),
        # get_linkedin_middle_east(),
        # get_linkedin_fusion_energy(),
        # get_linkedin_olympics(),
        
        # Research only (5)
        # get_research_guinness_speed(),
        # get_research_deepest_ocean(),
        # get_research_tallest_building(),
        # get_research_longest_flight(),
        # get_research_largest_telescope(),
        
        # Hungarian tests (25)
        # Blog posts (10)
        # get_blog_electric_vehicles_hu(),
        # get_blog_rainforests_hu(),
        # get_blog_skyscrapers_hu(),
        # get_blog_quantum_computing_hu(),
        # get_blog_tech_stocks_hu(),
        # get_blog_climate_summit_hu(),
        # get_blog_us_elections_hu(),
        # get_blog_ukraine_conflict_hu(),
        # get_blog_mrna_vaccines_hu(),
        # get_blog_world_cup_hu(),
        
        # LinkedIn posts (10)
        # get_linkedin_autonomous_cars_hu(),
        # get_linkedin_ocean_cleanup_hu(),
        # get_linkedin_green_buildings_hu(),
        # get_linkedin_ai_healthcare_hu(),
        # get_linkedin_ev_stocks_hu(),
        # get_linkedin_energy_crisis_hu(),
        # get_linkedin_eu_regulations_hu(),
        # get_linkedin_middle_east_hu(),
        # get_linkedin_fusion_energy_hu(),
        # get_linkedin_olympics_hu(),
        
        # Research only (5)
        # get_research_guinness_speed_hu(),
        # get_research_deepest_ocean_hu(),
        # get_research_largest_telescope_hu(),
    ]
    
    results = []
    for test_def in tests:
        result = await run_single_test(test_def, save_results=save_results)
        results.append(result)
    
    return results


# ============================================================================
# MAIN (when run directly)
# ============================================================================

async def main():
    """Main function for unit testing with integrated metrics"""
    print("=" * 80)
    print(" WORKFLOW UNIT TESTS - Comprehensive Metrics Measurement")
    print("=" * 80)
    
    results = await run_all_tests()
    
    print("\n" + "=" * 80)
    print("SUMMARY RESULTS WITH INTEGRATED METRICS")
    print("=" * 80)
    
    for result in results:
        status = " PASSED" if result.success else " FAILED"
        print(f"\n{status} - {result.test_name}")
        print(f"{'─' * 80}")
        
        # Workflow sequence metrics
        print(f"   Execution time: {result.execution_time:.2f}s")
        print(f"   Overall workflow accuracy: {result.overall_accuracy:.2%}")
        print(f"\n   Agent Metrics:")
        print(f"      Full sequence accuracy: {result.agent_accuracy:.2%}")
        print(f"      Unique sequence accuracy: {result.agent_unique_accuracy:.2%} ")
        print(f"   Tool Metrics:")
        print(f"      Full sequence accuracy: {result.tool_accuracy:.2%}")
        print(f"      Unique sequence accuracy: {result.tool_unique_accuracy:.2%} ")
        
        # Researcher metrics
        if result.researcher_metrics:
            rm = result.researcher_metrics
            print(f"\n Researcher Metrics:")
            print(f"      Overall score: {rm.overall_score:.2%}")
            print(f"      Relevance: {rm.relevance_score:.2%}")
            print(f"      Completeness: {rm.completeness_score:.2%}")
            print(f"      Source quality: {rm.source_quality_score:.2%}")
            print(f"      Citation accuracy: {rm.citation_accuracy:.2%}")
            print(f"      Source diversity: {rm.source_diversity:.2%}")
        else:
            print(f"\n Researcher Metrics: Not available")
        
        # Copywriter metrics
        if result.copywriter_metrics:
            cm = result.copywriter_metrics
            print(f"\n    Copywriter Metrics:")
            print(f"      Overall score: {cm.overall_score:.2%}")
            print(f"      Research utilization: {cm.research_utilization:.2%}")
            print(f"      Content coherence: {cm.content_coherence:.2%}")
            print(f"      Writing quality: {cm.writing_quality:.2%}")
            print(f"      Readability: {cm.readability_score:.2%}")
            print(f"      Engagement potential: {cm.engagement_potential:.2%}")
            print(f"      Format compliance: {cm.format_compliance:.2%}")
        else:
            print(f"\n    Copywriter Metrics: Not available")
        
        # Workflow evaluator metrics
        if result.workflow_metrics:
            wm = result.workflow_metrics
            print(f"\n   Workflow Evaluator Metrics:")
            print(f"      Workflow coherence: {wm.workflow_coherence:.2%}")
            print(f"      End-to-end quality: {wm.end_to_end_quality:.2%}")
        else:
            print(f"\n   Workflow Evaluator Metrics: Not available")
        
        # Errors
        if result.errors:
            print(f"\n    Errors:")
            for error in result.errors:
                print(f"      {error}")
    
    # Summary statistics
    total = len(results)
    passed = sum(1 for r in results if r.success)
    print(f"\n{'=' * 80}")
    print(f" Summary: {passed}/{total} tests passed ({passed/total:.0%})")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    asyncio.run(main())
