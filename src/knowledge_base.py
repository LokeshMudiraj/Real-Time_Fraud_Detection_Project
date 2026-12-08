
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge_base"
FAISS_DIR = PROJECT_ROOT / "faiss_db"

INDEX_NAME = "fraud_project_knowledge"


def get_embeddings():
    """Initialize Gemini embeddings."""
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )


def build_knowledge_base():
    """Read project documents and create a FAISS vector index."""

    documents = []

    for file_path in KNOWLEDGE_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")

        documents.append(
            Document(
                page_content=text,
                metadata={"source": file_path.name},
            )
        )

    if not documents:
        raise ValueError(
            "No text documents found in knowledge_base folder."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )

    chunks = splitter.split_documents(documents)

    embeddings = get_embeddings()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    FAISS_DIR.mkdir(parents=True, exist_ok=True)

    vector_store.save_local(
        str(FAISS_DIR),
        index_name=INDEX_NAME,
    )

    print(
        f"Successfully indexed {len(chunks)} document chunks."
    )

    return vector_store


def get_vector_store():
    index_file = FAISS_DIR / f"{INDEX_NAME}.faiss"
    metadata_file = FAISS_DIR / f"{INDEX_NAME}.pkl"

    if index_file.exists() and metadata_file.exists():
        try:
            print("Loading FAISS index...", flush=True)

            return FAISS.load_local(
                str(FAISS_DIR),
                get_embeddings(),
                index_name=INDEX_NAME,
                allow_dangerous_deserialization=True,
            )

        except Exception as e:
            print(f"FAISS loading failed: {e}", flush=True)
            print("Creating a fresh FAISS index...", flush=True)

    return build_knowledge_base()


if __name__ == "__main__":
    build_knowledge_base()
