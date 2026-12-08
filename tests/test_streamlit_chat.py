
import streamlit as st
from src.chatbot import get_chat_response

st.title("Chatbot Connection Test")

question = st.text_input("Ask a question")

if st.button("Send"):
    with st.spinner("Getting response..."):
        answer = get_chat_response(question)

    st.write(answer)
