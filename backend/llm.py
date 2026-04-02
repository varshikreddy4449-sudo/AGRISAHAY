"""
Groq Llama LLM Integration
"""
import os
import streamlit as st
from groq import Groq


@st.cache_resource
def initialize_groq_client():
    """Initialize Groq API client"""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("❌ GROQ_API_KEY not found in .env file")
        st.stop()
    return Groq(api_key=api_key)


def generate_response(client, prompt, model, temperature=0.4):
    """Generate response from Groq LLM"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature
    )
    return response.choices[0].message.content


def build_prompt(context, query, language):
    """Build the system prompt with context"""
    prompt = f"""
You are KisanSahai, an agriculture call centre assistant.

Instructions:
- Reply ONLY in {language}.
- Use simple farmer-friendly language.
- Give bullet points.
- Suggest natural methods first.
- If chemical pesticide needed, say "Consult agriculture officer before using chemical spray".
- If serious disease, suggest visiting agriculture office.

Context:
{context}

Farmer Question:
{query}

Answer:
"""
    return prompt
