
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from config import GOOGLE_API_KEY


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

PDF_PATH = (
    BASE_DIR / "data" /
    "Invest Telangana Global Summit 2026 Report.pdf"
)

VECTORSTORE_PATH = BASE_DIR / "vectorstore"


def load_and_split_pdf():
    """Load PDF and split it into fixed-size chunks."""

    try:
        # Check whether PDF exists
        if not PDF_PATH.exists():
            raise FileNotFoundError(
                f"PDF not found: {PDF_PATH}"
            )

        # Load PDF
        loader = PyPDFLoader(str(PDF_PATH))
        documents = loader.load()

        if not documents:
            raise ValueError("The PDF contains no readable pages.")

        print(f"Total PDF pages: {len(documents)}")

        # Fixed-size chunking
        text_splitter = CharacterTextSplitter(
            separator=" ",
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )

        chunks = text_splitter.split_documents(documents)

        if not chunks:
            raise ValueError(
                "No text chunks were created from the PDF."
            )

        print(f"Total chunks created: {len(chunks)}")

        return chunks

    except FileNotFoundError:
        raise

    except Exception as e:
        raise RuntimeError(
            f"Error while loading or splitting PDF: {e}"
        ) from e


def create_vectorstore(chunks):
    """Generate embeddings and store chunks in ChromaDB."""

    try:
        if not chunks:
            raise ValueError(
                "Cannot create vectorstore without chunks."
            )

        # Initialize embeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=GOOGLE_API_KEY
        )

        # Create ChromaDB
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(VECTORSTORE_PATH),
            collection_name="invest_telangana"
        )

        print("Vector database created successfully!")

        return vectorstore

    except Exception as e:
        raise RuntimeError(
            f"Error while creating vector database: {e}"
        ) from e


def run_ingestion():
    """Run the complete ingestion pipeline."""

    print("Starting PDF ingestion...")

    chunks = load_and_split_pdf()

    create_vectorstore(chunks)

    print("PDF ingestion completed successfully!")


# Main execution
if __name__ == "__main__":

    try:
        run_ingestion()

    except Exception as e:
        print(f"\nIngestion failed: {e}")
