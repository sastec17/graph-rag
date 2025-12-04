from langchain_postgres import PGVector
from langchain_openai import AzureOpenAIEmbeddings
import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os

load_dotenv()


# Use local PGVector store
def get_vector_store() -> PGVector:
    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDINGS_NAME"),
        openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    )

    # Local PostgreSQL connection string
    # Defaults to localhost:5432 with database 'vectordb'
    connection_string = os.environ.get(
        "PGVECTOR_CONNECTION_STRING",
        "postgresql+psycopg://postgres:postgres@localhost:5432/vectordb",
    )

    return PGVector(
        embeddings=embeddings,
        collection_name="my_docs",
        connection=connection_string,
    )


# Load documents from a web page
def load_documents():
    # Only keep post title, headers, and content from the full HTML.
    bs4_strainer = bs4.SoupStrainer(
        class_=("post-title", "post-header", "post-content")
    )
    loader = WebBaseLoader(
        web_paths=(
            "https://lilianweng.github.io/posts/2023-06-23-agent/",
            "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
            "https://lilianweng.github.io/posts/2025-05-01-thinking/",
        ),
        bs_kwargs={"parse_only": bs4_strainer},
    )
    docs = loader.load()
    return docs


def split_documents(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # chunk size (characters)
        chunk_overlap=200,  # chunk overlap (characters)
        add_start_index=True,  # track index in original document
    )
    all_splits = text_splitter.split_documents(docs)

    print(f"Split blog post into {len(all_splits)} sub-documents.")
    return all_splits


if __name__ == "__main__":
    vector_store = get_vector_store()
    docs = load_documents()
    all_splits = split_documents(docs)
    vector_store.add_documents(documents=all_splits)
    print("Added documents to the vector store.")
