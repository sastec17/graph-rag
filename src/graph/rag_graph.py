import os
import sys
from pydantic import BaseModel, Field
from typing import Literal, Dict, Any
from langchain_core.messages import AIMessage

from langgraph.graph import MessagesState
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from langchain_core.tools import tool

from src.tools.schemas import ToolArtifact


# Add the project root to sys.path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.database.vector_db_init import get_vector_store
from src.graph.prompts import GENERATE_PROMPT, GRADE_PROMPT, REWRITE_PROMPT

load_dotenv()

vectorstore = get_vector_store()
retriever = vectorstore.as_retriever()

response_model = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)


@tool
def retrieve_blog_posts(query: str) -> Dict[str, Any]:
    """Search and return information about Lilian Weng blog posts."""
    docs_and_scores = vectorstore.similarity_search_with_score(query, k=4)

    sources = []
    context_parts = []
    for i, (doc, score) in enumerate(docs_and_scores, 1):
        source_info = {
            "label": doc.metadata.get("source", f"Document {i}"),
            "url": doc.metadata.get("url", ""),
            "score": float(score),
        }
        sources.append(source_info)
        context_parts.append(f"Document {i}\n{doc.page_content}")

    return {
        "messages": [
            AIMessage(
                content="",
                additional_kwargs={
                    "context": "\n\n---\n\n".join(context_parts),
                    "sources": sources,
                },
            )
        ]
    }


retriever_tool = retrieve_blog_posts


def generate_query_or_respond(state: MessagesState):
    """Call the model to generate a response based on the current state. Given
    the question, it will decide to retrieve using the retriever tool, or simply respond to the user.
    """
    print("Generating response with retrieval...")
    response = response_model.bind_tools([retriever_tool]).invoke(state["messages"])
    return {"messages": [response]}


class GradeDocuments(BaseModel):
    """Grade documents using a binary score for relevance check."""

    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )


grader_model = response_model


def grade_documents(
    state: MessagesState,
) -> Literal["generate_answer", "rewrite_question"]:
    """Determine whether the retrieved documents are relevant to the question."""
    question = state["messages"][0].content
    msg = state["messages"][-1]
    context = msg.additional_kwargs

    prompt = GRADE_PROMPT.format(question=question, context=context)
    response = grader_model.with_structured_output(GradeDocuments).invoke(
        [{"role": "user", "content": prompt}]
    )
    score = response.binary_score

    if score == "yes":
        return "generate_answer"
    else:
        return "rewrite_question"


def rewrite_question(state: MessagesState):
    """Rewrite the original user question."""
    messages = state["messages"]
    question = messages[0].content
    prompt = REWRITE_PROMPT.format(question=question)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [HumanMessage(content=response.content)]}


def generate_answer(state: MessagesState):
    """Generate an answer."""
    question = state["messages"][0].content
    msg = state["messages"][-1]
    context = msg.additional_kwargs

    prompt = GENERATE_PROMPT.format(question=question, context=context)
    response = response_model.invoke([{"role": "user", "content": prompt}])

    response.response_metadata["sources"] = context.get("sources", [])
    print("RESPONSE SOURCES:", response.response_metadata["sources"])
    return {
        "messages": [response],
    }
