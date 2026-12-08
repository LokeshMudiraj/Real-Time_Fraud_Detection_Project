
import altair as alt
print("1. Altair imported", flush=True)

import pandas as pd
print("2. Pandas imported", flush=True)

import requests
print("3. Requests imported", flush=True)

import streamlit as st
print("4. Streamlit imported", flush=True)

from src.config import DATA_PATH, MODEL_PATH, FRAUD_THRESHOLD
print("5. Config imported", flush=True)

from src.preprocessing import engineer_features
print("6. Preprocessing imported", flush=True)

from src.chatbot import get_chat_response
print("7. Chatbot imported", flush=True)

print("All imports successful!", flush=True)

print("Starting chatbot test...", flush=True)
answer = get_chat_response("How many fraudulent transactions are present?")
print("Chatbot completed successfully!", answer, flush=True)