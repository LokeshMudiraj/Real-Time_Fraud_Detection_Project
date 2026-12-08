
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src.knowledge_base import get_vector_store

load_dotenv()

# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

# Load FAISS vector database
vector_store = get_vector_store()

# Chatbot prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an AI Fraud Intelligence Assistant.

        Your purpose is to answer questions about the
        Real-Time Fraud Detection System project.

        Use the provided project context to answer questions.

        RULES:
        1. Answer only questions related to fraud detection,
           this project, machine learning, transaction analytics,
           and fraud prevention.
        2. If information is missing, clearly say so.
        3. Never invent statistics or project features.
        4. Never claim access to live transactions.
        5. Never reveal API keys or confidential information.
        6. Explain technical concepts in simple professional English.

        Project context:
        {context}
        """
    ),
    ("human", "{question}")
])


def get_chat_response(question: str) -> str:
    print("CHATBOT: Starting request", flush=True)

    # Step 1: Retrieve relevant documents from FAISS
    print("CHATBOT: Starting FAISS document retrieval", flush=True)

    documents = vector_store.similarity_search(
        question,
        k=3
    )

    print(
        f"CHATBOT: Retrieved {len(documents)} documents",
        flush=True
    )

    context = "\n\n".join(
        document.page_content for document in documents
    )

    # Step 2: Prepare Gemini prompt
    print("CHATBOT: Preparing Gemini prompt", flush=True)

    messages = prompt.format_messages(
        context=context,
        question=question
    )

    # Step 3: Generate answer
    print("CHATBOT: Sending request to Gemini", flush=True)

    response = llm.invoke(messages)

    print("CHATBOT: Gemini response received", flush=True)

    if isinstance(response.content, str):
        return response.content

    return "\n".join(
        item["text"]
        for item in response.content
        if isinstance(item, dict) and item.get("type") == "text"
    )
