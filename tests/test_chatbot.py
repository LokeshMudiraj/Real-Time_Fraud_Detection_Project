
from src.chatbot import get_chat_response

question = "What locations are generated in the synthetic dataset?"

answer = get_chat_response(question)

print("\nAI FRAUD INTELLIGENCE ASSISTANT")
print("=" * 50)
print("Question:", question)
print("\nAnswer:", answer)
