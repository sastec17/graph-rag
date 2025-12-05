# import asyncio
import importlib
import inspect
import pkgutil
from typing import List

from src.graph.agent_graph import AgentGraph
from src.tools.base import MiMaizeyTool
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from src.graph.rag_graph import (
    generate_query_or_respond,
    grade_documents,
    rewrite_question,
    generate_answer,
    retriever_tool,
)


def load_tools_from_directory(package_path: str) -> List[MiMaizeyTool]:
    """
    Dynamically load and instantiate all tools from the given package.
    Expects package_path in dot notation (e.g. "tools.tool_directory").
    """
    tools = []
    # Import the package that contains our tools
    package = importlib.import_module(package_path)
    # Iterate through all modules in the package
    for _, modname, _ in pkgutil.iter_modules(package.__path__):
        full_module_name = f"{package_path}.{modname}"
        module = importlib.import_module(full_module_name)
        # Inspect each member of the module
        for name, cls in inspect.getmembers(module, inspect.isclass):
            # Check if it is a subclass of MiMaizeyTool (and not the base class itself)
            if issubclass(cls, MiMaizeyTool) and cls is not MiMaizeyTool:
                tools.append(cls())
    return tools


def create_mimaizey_graph() -> AgentGraph:
    """
    Creates a new instance of the AgentGraph with the user's tools and configuration.
    It automatically loads all tools from the tools directory.
    """
    configured_tools = load_tools_from_directory("src.tools.tool_directory")

    graph_config = {"configurable": {}}

    mimaizey_instance: AgentGraph = AgentGraph(
        tools=configured_tools, config=graph_config
    )
    mimaizey_instance.compile()

    return mimaizey_instance


def create_rag_graph():
    """
    Creates a multi-node RAG graph with routing, retrieval, grading, and generation.

    Flow:
    1. generate_query_or_respond: Router that decides to retrieve or respond directly
    2. retrieve: Calls retriever tool to fetch documents
    3. grade_documents: Grades retrieved documents for relevance
    4. rewrite_question: Rewrites question if documents not relevant
    5. generate_answer: Generates final answer from relevant documents
    """
    from langgraph.graph import MessagesState

    # Create a new StateGraph with MessagesState
    workflow = StateGraph(MessagesState)

    # Define the nodes we will cycle between
    workflow.add_node("generate_query_or_respond", generate_query_or_respond)
    workflow.add_node("retrieve", ToolNode([retriever_tool]))
    workflow.add_node("rewrite_question", rewrite_question)
    workflow.add_node("generate_answer", generate_answer)

    # Set entry point
    workflow.add_edge(START, "generate_query_or_respond")

    # Decide whether to retrieve
    workflow.add_conditional_edges(
        "generate_query_or_respond",
        # Assess LLM decision (call `retriever_tool` tool or respond to the user)
        tools_condition,
        {
            # Translate the condition outputs to nodes in our graph
            "tools": "retrieve",
            END: END,
        },
    )

    # Edges taken after the `retrieve` node is called
    workflow.add_conditional_edges(
        "retrieve",
        # Assess agent decision
        grade_documents,
    )
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("rewrite_question", "generate_query_or_respond")

    # Compile the graph
    compiled_graph = workflow.compile()
    return compiled_graph
