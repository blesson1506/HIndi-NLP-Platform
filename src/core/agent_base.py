"""
Agent base — LangChain/LangGraph agent factory and LLM provider abstraction.
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Type

from src.core.config import get_settings
from src.core.logger import get_logger

log = get_logger(__name__)


def create_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    **kwargs,
):
    """Factory to create a LangChain LLM based on provider.

    Supports: gemini, openai
    """
    settings = get_settings()
    provider = provider or settings.llm_provider
    model = model or settings.llm_model
    temperature = temperature if temperature is not None else settings.llm_temperature
    max_tokens = max_tokens or settings.llm_max_tokens

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set. Add it to your .env file.")

        llm = ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            max_output_tokens=max_tokens,
            google_api_key=api_key,
            **kwargs,
        )
        log.info(f"Created Gemini LLM: [bold]{model}[/bold]")

    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set. Add it to your .env file.")

        llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            **kwargs,
        )
        log.info(f"Created OpenAI LLM: [bold]{model}[/bold]")

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    return llm


def create_agent(
    tools: Optional[List] = None,
    system_prompt: str = "",
    provider: Optional[str] = None,
    model: Optional[str] = None,
    **kwargs,
):
    """Create a LangChain ReAct agent with tools.

    Args:
        tools: List of LangChain tools
        system_prompt: System message for the agent
        provider: LLM provider override
        model: Model name override
    """
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    llm = create_llm(provider=provider, model=model, **kwargs)
    tools = tools or []

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt or "You are a helpful Hindi NLP assistant."),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    if tools:
        llm_with_tools = llm.bind_tools(tools)
    else:
        llm_with_tools = llm

    from langchain.agents import create_tool_calling_agent

    agent = create_tool_calling_agent(llm, tools, prompt) if tools else None

    if agent:
        executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            max_iterations=kwargs.get("max_iterations", 10),
            handle_parsing_errors=True,
        )
        return executor

    return llm


def build_state_graph(
    nodes: Dict[str, Callable],
    edges: List[tuple],
    entry_point: str,
    state_schema: Optional[Type] = None,
):
    """Build a LangGraph state graph for multi-step agent workflows.

    Args:
        nodes: Dict of node_name → callable
        edges: List of (source, target) or (source, target, condition)
        entry_point: Starting node name
        state_schema: TypedDict class for state
    """
    from langgraph.graph import END, StateGraph

    graph = StateGraph(state_schema) if state_schema else StateGraph(dict)

    # Add nodes
    for name, func in nodes.items():
        graph.add_node(name, func)

    # Add edges
    for edge in edges:
        if len(edge) == 2:
            src, dst = edge
            if dst == "END":
                graph.add_edge(src, END)
            else:
                graph.add_edge(src, dst)
        elif len(edge) == 3:
            src, condition_fn, mapping = edge
            graph.add_conditional_edges(src, condition_fn, mapping)

    graph.set_entry_point(entry_point)
    return graph.compile()


def invoke_llm_with_retry(
    llm,
    prompt: str,
    max_retries: int = 3,
    backoff_factor: float = 2.0,
) -> str:
    """Invoke an LLM with exponential backoff retry logic."""
    import time

    for attempt in range(max_retries):
        try:
            response = llm.invoke(prompt)
            if hasattr(response, "content"):
                return response.content
            return str(response)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = backoff_factor ** attempt
            log.warning(f"LLM call failed (attempt {attempt + 1}): {e}. Retrying in {wait}s...")
            time.sleep(wait)

    return ""
