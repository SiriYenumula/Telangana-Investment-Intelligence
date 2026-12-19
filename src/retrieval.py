
from pathlib import Path

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from config import GOOGLE_API_KEY


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
VECTORSTORE_PATH = BASE_DIR / "vectorstore"


def create_hybrid_retriever():
    """Create BM25 and vector retrievers and combine them."""

    try:
        # Step 1: Check vector database
        if not VECTORSTORE_PATH.exists():
            raise FileNotFoundError(
                "Vector database not found. Run ingestion first."
            )

        # Step 2: Initialize embedding model
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=GOOGLE_API_KEY
        )

        # Step 3: Load existing ChromaDB
        vectorstore = Chroma(
            collection_name="invest_telangana",
            persist_directory=str(VECTORSTORE_PATH),
            embedding_function=embeddings
        )

        # Step 4: Create vector retriever
        vector_retriever = vectorstore.as_retriever(
            search_kwargs={"k": 5}
        )

        # Step 5: Get stored documents for BM25
        stored_data = vectorstore.get()

        documents = stored_data.get("documents") or []
        metadatas = stored_data.get("metadatas") or []

        docs = []

        for content, metadata in zip(documents, metadatas):
            if content and content.strip():
                docs.append(
                    Document(
                        page_content=content,
                        metadata=metadata or {}
                    )
                )

        if not docs:
            raise ValueError(
                "No documents found in ChromaDB. Check ingestion."
            )

        # Step 6: Create BM25 retriever
        bm25_retriever = BM25Retriever.from_documents(docs)
        bm25_retriever.k = 5

        # Step 7: Combine BM25 and vector retrieval
        hybrid_retriever = EnsembleRetriever(
            retrievers=[
                bm25_retriever,
                vector_retriever
            ],
            weights=[0.5, 0.5]
        )

        return hybrid_retriever

    except Exception as e:
        raise RuntimeError(
            f"Error creating hybrid retriever: {e}"
        ) from e


if __name__ == "__main__":

    try:
        retriever = create_hybrid_retriever()

        question = (
            "What are the investment amounts for Data Centres, "
            "General Manufacturing and Power & Clean Tech?"
        )

        results = retriever.invoke(question)

        print("\nHybrid Retrieval Results:\n")

        for index, document in enumerate(results, start=1):
            page = document.metadata.get("page")

            if page is not None:
                page = int(page) + 1
                print(f"\nResult {index} - Page {page}:")
            else:
                print(f"\nResult {index} - Page unknown:")

            print(document.page_content)

    except Exception as e:
        print(f"\nRetrieval failed: {e}")
