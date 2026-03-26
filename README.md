# Research Assistant

Multi-agent research and content generation workflow with:

- a Supervisor agent for orchestration,
- a Researcher agent for web research,
- a Copywriter agent for content generation,
- optional voice input (Whisper),
- modern desktop GUI,
- workflow-level evaluation and test tooling.

## What This Project Does

The system routes user requests through an agentic workflow:

1. Supervisor analyzes the task and decides the next step.
2. Researcher collects and synthesizes information from the web.
3. Copywriter creates output content (blog or LinkedIn style) using research reports.

The project also includes a comprehensive evaluation suite for:

- sequence accuracy (agent/tool call order),
- content quality metrics,
- workflow coherence,
- model comparison across multiple LLMs.

## Main Features

- LangGraph-based multi-agent orchestration
- Dynamic model switching for Researcher and Copywriter
- Support for local Ollama and OpenAI models
- Tavily-based web search and extraction tools
- Rich terminal test runner
- Voice input via OpenAI Whisper (microphone and file)
- CustomTkinter modern GUI

## Project Structure

```text
Research-assistant/
├─ Agents/
│  ├─ supervisor.py        # Orchestrator agent graph
│  ├─ researcher.py        # Web research tools + research report generation
│  ├─ copywriter.py        # Content generation tools
│  └─ model_config.py      # Model registry and runtime model switching
├─ evaluation/
│  ├─ run_workflow_tests.py   # Interactive test runner
│  ├─ workflow_unit_tests.py  # Test definitions and execution logic
│  ├─ researcher_metrics.py
│  ├─ copywriter_metrics.py
│  ├─ workflow_evaluator.py
│  └─ semantic_similarity.py
├─ prompts/                # System prompts used by agents
├─ example_content/        # Reference writing formats
├─ gui_modern.py           # Desktop GUI
├─ input_manager.py        # Unified text/voice input manager
├─ voice_input.py          # Whisper-based speech-to-text
└─ requirements.txt
```

## Requirements

- Python 3.10+
- Pip
- Optional but recommended: Ollama (for local models)
- Optional: OpenAI API key (for GPT models)
- Tavily API key (required for web search tools)

