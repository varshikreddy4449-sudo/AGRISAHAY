"""
AgriSahai AI - Main Entry Point
Farmer Call Centre Assistant with RAG, Voice Input/Output
"""
import os
from dotenv import load_dotenv
import streamlit as st

from frontend.ui import (
    setup_page, render_sidebar, render_header, render_chat_history,
    render_voice_input, render_text_input, process_query, render_footer,
    dashboard_page, weather_alert_page, govt_scheme_page, market_price_page
)
from backend.embedding import create_faiss_index
from backend.llm import initialize_groq_client

# Load environment variables
load_dotenv()

# Setup page
setup_page()

# Default knowledge base
DEFAULT_DOCUMENTS = [
    "For wheat crop, irrigation should be done every 20 to 25 days depending on soil moisture.",
    "If tomato leaves are curling, it may be due to viral infection or overwatering.",
    "To control aphids in cotton, use neem oil spray or recommended insecticides.",
    "DAP fertilizer is usually applied during sowing stage for better root growth.",
    "Yellow leaves in rice may indicate nitrogen deficiency.",
    "If pests are attacking chilli plants, use neem-based pesticides or consult agricultural officer for recommended spray.",
    "For improving soil fertility, farmers should use organic compost and rotate crops regularly.",
    "If sugarcane crop shows red rot disease symptoms, remove infected plants and use resistant varieties.",
    "If brinjal has fruit borer problem, use pheromone traps and recommended pesticide spray."
]

# Initialize clients
client = initialize_groq_client()

# Render sidebar and get settings
language, model_choice, temperature, top_k, voice_output, documents, menu = render_sidebar(DEFAULT_DOCUMENTS)

# Create FAISS index (cached after first run)
index, embed_model, documents = create_faiss_index(tuple(documents))

# Routing based on menu selection
if menu == "Dashboard":
    dashboard_page()

elif menu == "Weather Alerts":
    weather_alert_page(client, language, model_choice)

elif menu == "Govt Schemes":
    govt_scheme_page(client, language, model_choice)

elif menu == "Market Prices":
    market_price_page(client, language, model_choice)

else:  # Crop Advisory Chat (default)
    render_header()
    render_chat_history()

    # Voice input
    voice_query = render_voice_input()

    # Text input
    user_query = render_text_input()

    # Determine final query (voice takes priority)
    final_query = voice_query if voice_query else user_query

    # Process query if provided
    if final_query:
        process_query(
            final_query, client, index, documents, embed_model,
            language, model_choice, temperature, top_k, voice_output
        )

# Footer
render_footer()
