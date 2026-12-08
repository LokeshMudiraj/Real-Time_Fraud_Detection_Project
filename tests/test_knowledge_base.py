
from src.knowledge_base import CHROMA_DIR
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

vector_store = Chroma(
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings,
    collection_name="fraud_project_knowledge"
)

question = "How many fraudulent transactions are present in the dataset?"

results = vector_store.similarity_search(question, k=2)

print("\nRETRIEVED PROJECT INFORMATION")
print("=" * 50)

for document in results:
    print(document.page_content)
    print("-" * 50)
