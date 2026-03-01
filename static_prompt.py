# import libraries
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
import streamlit as st

# load environment variables (.env file must contain GROQ_API_KEY)
load_dotenv()

# initialize model
model = ChatGroq(
    model="llama-3.1-8b-instant"
)

# UI
st.header("Research Tool")

# user input
user_input = st.text_input("Enter your prompt")

# button click
if st.button("Summarize"):
    if user_input:
        result = model.invoke(user_input)
        st.write(result.content)
    else:
        st.warning("Please enter some text")