import logging
import os
import sys
from typing import Type

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

# Add the project root to sys.path for imports
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
)

from src.database.vector_db_init import get_vector_store
from src.tools.base import MiMaizeyTool
from src.tools.schemas import ToolArtifact, ToolSource

logger = logging.getLogger(__name__)


# Define the input schema for the RAG tool
class RAGToolInput(BaseModel):
    query: str = Field(
        description="The question or query to search for in the knowledge base"
    )
    num_documents: int = Field(
        default=4, description="Number of relevant documents to retrieve (default: 4)"
    )


class RAGTool(MiMaizeyTool):
    name: str = "rag_retrieval_tool"
    description: str = """
    You have access to a tool that retrieves context from a database. Use the tool to 
    help answer user queries.
    """
    args_schema: Type[BaseModel] = RAGToolInput

    async def _arun(
        self,
        query: str,
        config: RunnableConfig,
        num_documents: int = 4,
    ) -> tuple[str, ToolArtifact]:
        """
        Retrieve relevant documents from the knowledge base.

        Args:
            query: The user's question or search query
            num_documents: Number of documents to retrieve
            config: Runtime configuration

        Returns:
            Tuple of (context, ToolArtifact with sources)
        """
        vector_store = get_vector_store()
        try:
            docs_and_scores = vector_store.similarity_search_with_score(
                query, k=num_documents
            )

            context_parts = []
            sources = []
            for i, (doc, _) in enumerate(docs_and_scores, 1):
                context_parts.append(f"Document {i}\n{doc.page_content}\n")
                # Extract source information from document metadata
                source_label = doc.metadata.get("source", f"Document {i}")
                source_url = doc.metadata.get("url", "")
                sources.append(ToolSource(label=source_label, url=source_url))

            context = "\n---\n".join(context_parts)

            logger.info(f"RAG Tool retrieved {len(docs_and_scores)} relevant documents")

            return context, ToolArtifact(
                sources=sources,
                metadata={
                    "query": query,
                    "num_documents_retrieved": len(docs_and_scores),
                    "document_scores": [float(score) for _, score in docs_and_scores],
                },
            )

        except Exception as e:
            logger.exception(f"Error in RAG tool: {e}")
            return (
                f"An error occurred while retrieving information: {str(e)}",
                ToolArtifact(sources=[], metadata={"query": query, "error": str(e)}),
            )
