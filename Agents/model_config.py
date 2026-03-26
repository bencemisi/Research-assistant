"""
Model Configuration Module

This module manages LLM model configuration for the researcher and copywriter agents.
Allows dynamic model switching for testing purposes.
"""

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

# Available models (both Ollama and OpenAI)
AVAILABLE_MODELS = [
    "gpt-5-mini-2025-08-07",  # OpenAI GPT-5 via API
    "llama3.1:8b",  # Ollama Llama 3.1 8B
    "qwen3:8b",  # Ollama Qwen3 8B
]

# Default models for each agent
DEFAULT_RESEARCHER_MODEL = "llama3.1:8b"
DEFAULT_COPYWRITER_MODEL = "qwen3:8b"

# Global model configuration
_current_researcher_model = DEFAULT_RESEARCHER_MODEL
_current_copywriter_model = DEFAULT_COPYWRITER_MODEL

# Model instances cache
_researcher_llm_cache = {}
_copywriter_llm_cache = {}


def set_researcher_model(model_name: str):
    """
    Set the model for the researcher agent
    
    Args:
        model_name: Name of the Ollama model to use
    """
    global _current_researcher_model
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Model {model_name} not in available models: {AVAILABLE_MODELS}")
    
    old_model = _current_researcher_model
    _current_researcher_model = model_name
    print(f"Researcher model set: {old_model} → {model_name}")


def set_copywriter_model(model_name: str):
    """
    Set the model for the copywriter agent
    
    Args:
        model_name: Name of the Ollama model to use
    """
    global _current_copywriter_model
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Model {model_name} not in available models: {AVAILABLE_MODELS}")
    
    old_model = _current_copywriter_model
    _current_copywriter_model = model_name
    print(f"Copywriter model set: {old_model} → {model_name}")


def get_researcher_model() -> str:
    """Get current researcher model name"""
    return _current_researcher_model


def get_copywriter_model() -> str:
    """Get current copywriter model name"""
    return _current_copywriter_model


def create_researcher_llm():
    """
    Create LLM instance for researcher with current configuration.
    Supports both Ollama and OpenAI models.
    
    Returns:
        ChatOllama or ChatOpenAI instance
    """
    global _researcher_llm_cache
    
    # Check if we have a cached instance for this model
    if _current_researcher_model not in _researcher_llm_cache:
        print(f"Creating researcher LLM with model: {_current_researcher_model}")
        
        # Check if this is an OpenAI model
        if _current_researcher_model.startswith("gpt-"):
            _researcher_llm_cache[_current_researcher_model] = ChatOpenAI(
                model=_current_researcher_model,
                reasoning_effort="low",
            )
        else:
            # Ollama model
            _researcher_llm_cache[_current_researcher_model] = ChatOllama(
                model=_current_researcher_model,
                temperature=0.1,
            )
    else:
        print(f"Reusing cached researcher LLM: {_current_researcher_model}")
    
    return _researcher_llm_cache[_current_researcher_model]


def create_copywriter_llm():
    """
    Create LLM instance for copywriter with current configuration.
    Supports both Ollama and OpenAI models.
    
    Returns:
        ChatOllama or ChatOpenAI instance
    """
    global _copywriter_llm_cache
    
    # Check if we have a cached instance for this model
    if _current_copywriter_model not in _copywriter_llm_cache:
        print(f"Creating copywriter LLM with model: {_current_copywriter_model}")
        
        # Check if this is an OpenAI model
        if _current_copywriter_model.startswith("gpt-"):
            _copywriter_llm_cache[_current_copywriter_model] = ChatOpenAI(
                model=_current_copywriter_model,
                reasoning_effort="low",
            )
        else:
            # Ollama model
            _copywriter_llm_cache[_current_copywriter_model] = ChatOllama(
                model=_current_copywriter_model,
                temperature=0.1,
            )
    else:
        print(f"Reusing cached copywriter LLM: {_current_copywriter_model}")
    
    return _copywriter_llm_cache[_current_copywriter_model]


def reset_models():
    """Reset both models to default"""
    global _current_researcher_model, _current_copywriter_model
    
    print(f"Resetting models to default...")
    print(f"   Researcher: {DEFAULT_RESEARCHER_MODEL}")
    print(f"   Copywriter: {DEFAULT_COPYWRITER_MODEL}")
    _current_researcher_model = DEFAULT_RESEARCHER_MODEL
    _current_copywriter_model = DEFAULT_COPYWRITER_MODEL
    print(f"Models reset complete")


def set_both_models(model_name: str):
    """
    Set the same model for both researcher and copywriter
    
    Args:
        model_name: Name of the Ollama model to use
    """
    print(f"\nSetting both models to: {model_name}")
    set_researcher_model(model_name)
    set_copywriter_model(model_name)
    print(f"Both models configured\n")


def get_model_info() -> dict:
    """
    Get current model configuration info
    
    Returns:
        Dictionary with current model names
    """
    return {
        "researcher": _current_researcher_model,
        "copywriter": _current_copywriter_model,
        "available_models": AVAILABLE_MODELS
    }


def cleanup_models():
    """
    Cleanup all loaded model caches.
    Call this at the end of testing to free up resources.
    """
    global _researcher_llm_cache, _copywriter_llm_cache
    
    _researcher_llm_cache.clear()
    _copywriter_llm_cache.clear()
    print(" All model caches cleared")
