import operator
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, field_validator
from typing import Annotated, List
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import StateGraph, add_messages, END
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool, InjectedToolCallId
from langgraph.checkpoint.memory import MemorySaver
from langchain_tavily import TavilySearch, TavilyExtract
from datetime import datetime
from langgraph.types import Command

# Load the researcher system prompt
# Get the path relative to the Agents folder
import os.path
_current_dir = os.path.dirname(__file__)
_prompt_path = os.path.join(_current_dir, "..", "prompts", "researcher.md")
researcher_prompt = open(_prompt_path, "r").read()

# Import model configuration - use absolute import to ensure same module instance
from Agents import model_config

# API kulcsok beállítása
def load_api_keys():
    """API kulcsok betöltése a fájlokból"""
    try:
        _api_key_path = os.path.join(_current_dir, "..", "Api_Keys.txt", "tavily.txt")
        with open(_api_key_path, "r") as f:
            os.environ["TAVILY_API_KEY"] = f.read().strip()
        print("API kulcsok sikeresen betöltve")
    except Exception as e:
        print(f"Hiba az API kulcsok betöltésekor: {e}")

load_api_keys()

@tool
async def search_web(
    query: str,
    number_results: int = 3
    ):
    """Search the web and get back a list of search results including the page title, url, and a short summary of each webpage.

    Args:
        query: The search query.
        num_results: The number of results to return, max is 3.

    Returns:
        A dictionary of the search results.
    """
    web_search = TavilySearch(max_results=min(number_results, 3), topic="general")
    search_results = web_search.invoke(input={"query": query})
    
    processed_results = {
        "query": query,
        "results": []
    }

    # Light processing of the search results to return a subset of the data
    for result in search_results["results"]:
        processed_results["results"].append({
            "title": result["title"],
            "url": result["url"],
            "content_preview": result["content"]
        })

    return processed_results

@tool
async def extract_content_from_webpage(urls: List[str]):
    """Extract the content from a webpage.

    Args:
        url: The url of the webpage to extract content from.

    Returns:
        A list of dictionaries containing the extracted content from each webpage.
    """
    web_extract = TavilyExtract()
    results = web_extract.invoke(input={"urls": urls})["results"]
    return results

class ResearchReport(BaseModel):
    """A comprehensive research report."""
    topic: str
    report: str
    
    @field_validator('topic')
    @classmethod
    def validate_topic(cls, v):
        if not v:
            raise ValueError("Topic is required")
        return v.strip()
    
    @field_validator('report')
    @classmethod
    def validate_report(cls, v):
        if not v:
            raise ValueError("Report is required")
        # Csak információs üzenet
        if len(v.strip()) < 200:
            print(f"INFO: Report length is {len(v.strip())} characters.")
        return v.strip()

@tool
async def generate_research_report(
    topic: str,
    report: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
    ):
    """Generate a comprehensive research report on a specific topic. This tool saves the report to state so it can be accessed by other agents (like the copywriter).

    IMPORTANT: You must provide BOTH parameters:
    - You must not call this tool first. The fist step is to search the web and gather information.
    - topic: A clear, descriptive title for the research report
    - report: The complete research report content based on the web search results you gathered
    
    The report must be well-structured and contain substantial information:
    - Write the report in markdown format with proper headings and sections
    - Include concrete data, statistics, facts, and insights from the web search results
    - Synthesize information from multiple sources you found
    - Minimum length: 300-500 words with meaningful content
    - Always include a Citations section at the end with sources and URLs from your searches
    
    The copywriter depends on receiving high-quality research reports to create engaging content.

    Args:
        topic: A clear, descriptive title for the research report (e.g., "AI Industry Trends in 2025")
        report: The comprehensive research report in markdown format, synthesized from your web search results, with citations
    
    Returns:
        The research report saved to state for use by other agents.
    """
    research_report = ResearchReport.model_validate({
        "topic": topic,
        "report": report
        })

    # We use the Command primitive to update the state with the research report and add a tool message to the conversation with the generated report.
    return Command(update={
        "research_reports": [research_report],
        "messages": [ToolMessage(
            name="generate_research_report",
            content=research_report.model_dump_json(),
            tool_call_id=tool_call_id,
            )],
        })



class ResearcherState(BaseModel):
    """State for the Researcher agent.
    
    The research_reports attribute is shared with the supervisor state. This allows the supervisor to access the research reports generated by the researcher and share them with the other nodes.
    """

    messages: Annotated[list, add_messages] = []
    research_reports: Annotated[list, operator.add] = []
    """The topic to research."""

tools = [
    search_web, 
    extract_content_from_webpage,
    generate_research_report
    ]

def _get_llm_with_tools():
    """Get LLM with tools bound - allows dynamic model switching"""
    llm = model_config.create_researcher_llm()
    print(f"Researcher using model: {llm.model}")
    return llm.bind_tools(tools)

async def researcher(state: ResearcherState):
    """The main researcher agent."""
    llm_with_tools = _get_llm_with_tools()
    response = llm_with_tools.invoke([
        SystemMessage(content=researcher_prompt.format(current_datetime=datetime.now()))
        ] + state.messages)
    return {"messages": [response]}

async def researcher_router(state: ResearcherState) -> str:
    """Route to the tools node if the researcher makes a tool call."""
    if state.messages[-1].tool_calls:
        return "tools"
    return END


builder = StateGraph(ResearcherState)

builder.add_node(researcher)
builder.add_node("tools", ToolNode(tools))

builder.set_entry_point("researcher")
builder.add_edge("tools", "researcher")
builder.add_conditional_edges(
    "researcher",
    researcher_router,
    {
        "tools": "tools",
        END: END,
    }
)

graph = builder.compile()

# Visualize the graph
# from IPython.display import Image
# Image(graph.get_graph().draw_mermaid_png())