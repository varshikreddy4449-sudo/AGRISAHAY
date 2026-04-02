"""
Streamlit UI Components & Frontend Logic
"""
import streamlit as st
import pandas as pd
import asyncio
from datetime import datetime
from streamlit_mic_recorder import mic_recorder

from backend.llm import initialize_groq_client, generate_response, build_prompt
from backend.embedding import load_embedding_model, create_faiss_index, search_documents
from backend.audio import speech_to_text, generate_tts, get_voice_for_language
from backend.pdf_handler import extract_pdf_text, chunk_text


def setup_page():
    """Configure Streamlit page settings"""
    st.set_page_config(
        page_title="AgriSahai AI",
        page_icon="🌾",
        layout="wide"
    )

    _apply_custom_css()


@st.cache_resource
def _apply_custom_css():
    """Cache CSS application to avoid re-rendering on every load"""
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

    /* ══════════════════════════════════════════
       DESIGN TOKENS — HIGH CONTRAST PALETTE
    ══════════════════════════════════════════ */
    :root {
        --forest:       #1B5E20;
        --forest-mid:   #2E7D32;
        --forest-light: #388E3C;
        --forest-pale:  rgba(27,94,32,0.08);
        --gold:         #b8860b;
        --gold-bright:  #d4a017;
        --gold-border:  rgba(184,134,11,0.35);
        --text-dark:    #1a1a1a;
        --text-mid:     #2a2a2a;
        --text-muted:   #555555;
        --white:        #ffffff;
        --card:         #ffffff;
        --card-border:  rgba(27,94,32,0.18);
        --shadow-sm:    0 2px 14px rgba(0,0,0,0.08);
        --shadow-md:    0 6px 30px rgba(0,0,0,0.12);
        --shadow-lg:    0 12px 48px rgba(0,0,0,0.15);
    }

    /* ══════════════════════════════════════════
       BASE & BACKGROUND
    ══════════════════════════════════════════ */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: var(--text-dark) !important;
        background-color: #eef2ee !important;
    }

    .stApp {
        min-height: 100vh;
        position: relative;
        background: #eef2ee !important;
    }

    @keyframes pageIn {
        from { opacity: 0; transform: translateY(16px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .main .block-container {
        animation: pageIn 0.7s ease both;
        padding-top: 0 !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        max-width: 960px;
    }

    /* ══════════════════════════════════════════
       SIDEBAR — Deep forest green panel
    ══════════════════════════════════════════ */
    [data-testid="stSidebar"] {
        background: linear-gradient(175deg, #1e3d28 0%, #243d2c 50%, #1a3323 100%) !important;
        border-right: none !important;
        box-shadow: 4px 0 32px rgba(0,0,0,0.22) !important;
    }
    [data-testid="stSidebar"] * { color: #e8f0e9 !important; }

    /* Sidebar brand */
    [data-testid="stSidebar"] .sb-brand {
        padding: 10px 0 22px;
        border-bottom: 1px solid rgba(232,240,233,0.12);
        margin-bottom: 20px;
    }
    [data-testid="stSidebar"] .sb-brand-logo {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 4px;
    }
    [data-testid="stSidebar"] .sb-brand-icon {
        width: 38px; height: 38px;
        background: linear-gradient(135deg, #4e9066, #2d5a3d);
        border-radius: 10px;
        display: flex; align-items: center; justify-content: center;
        box-shadow: 0 4px 14px rgba(0,0,0,0.3);
    }
    [data-testid="stSidebar"] .sb-brand-name {
        font-family: 'Playfair Display', serif;
        font-size: 1.4rem;
        font-weight: 700;
        color: #f5e6c0 !important;
        letter-spacing: 0.01em;
    }
    [data-testid="stSidebar"] .sb-brand-tagline {
        font-size: 0.68rem;
        color: rgba(232,240,233,0.45) !important;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }

    /* Section headings */
    [data-testid="stSidebar"] .sb-section-head {
        font-size: 0.65rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: rgba(232,240,233,0.4) !important;
        font-weight: 600;
        margin: 18px 0 8px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    [data-testid="stSidebar"] .sb-section-head::after {
        content: '';
        flex: 1;
        height: 1px;
        background: rgba(232,240,233,0.1);
    }

    /* Language pill display */
    .lang-display {
        display: flex;
        gap: 6px;
        margin: 6px 0 12px;
        flex-wrap: wrap;
    }
    .lang-pill {
        padding: 5px 13px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        border: 1px solid rgba(232,240,233,0.18);
        background: rgba(255,255,255,0.05);
        color: rgba(232,240,233,0.55);
        transition: all 0.2s;
    }
    .lang-pill.active {
        background: linear-gradient(135deg, #4e9066, #2d5a3d);
        border-color: #4e9066;
        color: #fff !important;
        box-shadow: 0 2px 12px rgba(78,144,102,0.4);
    }

    [data-testid="stSidebar"] label {
        color: rgba(232,240,233,0.5) !important;
        font-weight: 500;
        font-size: 0.8rem;
        letter-spacing: 0.04em;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: rgba(255,255,255,0.06) !important;
        border: 1px solid rgba(232,240,233,0.15) !important;
        border-radius: 10px !important;
        color: #e8f0e9 !important;
        transition: border-color 0.2s, background 0.2s;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div:hover {
        border-color: rgba(78,144,102,0.5) !important;
        background: rgba(255,255,255,0.1) !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] * { color: #e8f0e9 !important; }
    [data-testid="stSidebar"] .stSlider > div > div > div > div { background: #4e9066 !important; }
    [data-testid="stSidebar"] .stCheckbox label { color: rgba(232,240,233,0.75) !important; font-size: 0.83rem !important; }

    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        background: rgba(255,255,255,0.06) !important;
        border: 1px solid rgba(232,240,233,0.15) !important;
        color: rgba(232,240,233,0.85) !important;
        border-radius: 10px !important;
        font-weight: 600;
        font-size: 0.8rem;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        padding: 11px 16px !important;
        transition: all 0.22s ease;
        margin-bottom: 8px;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(78,144,102,0.22) !important;
        border-color: rgba(78,144,102,0.55) !important;
        color: #fff !important;
        transform: translateX(2px);
        box-shadow: 0 0 16px rgba(78,144,102,0.25);
    }
    [data-testid="stSidebar"] hr { border: none !important; border-top: 1px solid rgba(232,240,233,0.08) !important; margin: 14px 0 !important; }
    [data-testid="stSidebar"] .stInfo,
    [data-testid="stSidebar"] .stInfo * {
        background: rgba(78,144,102,0.1) !important;
        border: 1px solid rgba(78,144,102,0.2) !important;
        border-left: 3px solid #4e9066 !important;
        border-radius: 8px !important;
        color: rgba(232,240,233,0.65) !important;
        font-size: 0.78rem !important;
    }
    [data-testid="stSidebar"] .stSuccess {
        background: rgba(78,144,102,0.15) !important;
        border-left: 3px solid #4e9066 !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebar"] .stWarning {
        background: rgba(184,134,11,0.12) !important;
        border-left: 3px solid #d4a017 !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] {
        background: rgba(255,255,255,0.05) !important;
        border: 1px dashed rgba(78,144,102,0.35) !important;
        border-radius: 10px !important;
    }

    /* ══════════════════════════════════════════
       HEADER — white text over field background
    ══════════════════════════════════════════ */
    .agri-header {
        text-align: center;
        padding: 36px 24px 28px;
        animation: pageIn 0.6s ease both;
        background: linear-gradient(160deg, #071a0b 0%, #0d2b14 30%, #1B5E20 70%, #2E7D32 100%);
        border-radius: 16px 16px 0 0;
        position: relative;
        overflow: hidden;
        z-index: 100;
    }
    .agri-header::before {
        content: '';
        position: absolute;
        inset: 0;
        background: radial-gradient(ellipse at 50% -20%, rgba(212,160,23,0.25) 0%, transparent 65%);
        pointer-events: none;
    }
    .agri-badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: rgba(0,0,0,0.45);
        border: 1px solid rgba(255,255,255,0.4);
        border-radius: 20px;
        padding: 5px 16px;
        font-size: 0.7rem;
        font-weight: 600;
        color: #ffffff !important;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 16px;
    }
    .agri-badge-dot {
        width: 6px; height: 6px;
        border-radius: 50%;
        background: #69f0ae;
        animation: dotPulse 2.2s ease-in-out infinite;
    }
    @keyframes dotPulse {
        0%,100% { transform: scale(1); opacity: 1; }
        50%      { transform: scale(1.5); opacity: 0.5; }
    }
    .agri-emblem {
        width: 62px; height: 62px;
        margin: 0 auto 16px;
        border-radius: 50%;
        background: rgba(255,255,255,0.15);
        border: 2px solid rgba(255,255,255,0.7);
        display: flex; align-items: center; justify-content: center;
        box-shadow: 0 4px 24px rgba(0,0,0,0.5), 0 0 30px rgba(255,255,255,0.1);
        animation: emblemFloat 5s ease-in-out infinite;
    }
    @keyframes emblemFloat {
        0%,100% { transform: translateY(0); }
        50%      { transform: translateY(-4px); }
    }
    .agri-title {
        font-family: 'Playfair Display', serif;
        font-size: 2.4rem;
        font-weight: 700;
        color: #ffffff !important;
        text-shadow: 0 2px 20px rgba(0,0,0,0.8), 0 0 40px rgba(0,0,0,0.5);
        letter-spacing: -0.01em;
        line-height: 1.2;
        margin: 0 0 8px;
    }
    .agri-title-accent { color: #81c784 !important; }
    .agri-gold-divider {
        width: 200px;
        height: 2px;
        margin: 12px auto;
        background: linear-gradient(90deg, transparent, #d4a017, transparent);
        border-radius: 2px;
    }
    .agri-tags {
        display: flex;
        justify-content: center;
        gap: 8px;
        flex-wrap: wrap;
        margin-top: 10px;
    }
    .agri-tag {
        background: rgba(0,0,0,0.3);
        border: 1px solid rgba(255,255,255,0.25);
        border-radius: 6px;
        padding: 4px 12px;
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #e8f5e9;
    }

    /* ══════════════════════════════════════════
       CHAT MESSAGES — solid white cards
    ══════════════════════════════════════════ */
    [data-testid="stChatMessage"] {
        background: #ffffff !important;
        border-radius: 18px !important;
        border: 1px solid rgba(27,94,32,0.18) !important;
        backdrop-filter: none !important;
        margin-bottom: 10px !important;
        animation: msgIn 0.35s cubic-bezier(0.25,0.8,0.25,1) both;
        box-shadow: 0 2px 16px rgba(0,0,0,0.14);
        transition: box-shadow 0.22s, transform 0.2s;
    }
    [data-testid="stChatMessage"]:hover {
        box-shadow: 0 6px 28px rgba(0,0,0,0.18);
        transform: translateY(-1px);
    }
    @keyframes msgIn {
        from { opacity: 0; transform: translateY(10px) scale(0.99); }
        to   { opacity: 1; transform: translateY(0) scale(1); }
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: #f0f7f1 !important;
        border-color: rgba(27,94,32,0.25) !important;
        border-left: 4px solid var(--forest-mid) !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background: #ffffff !important;
        border-color: rgba(184,134,11,0.2) !important;
        border-left: 4px solid var(--gold-bright) !important;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] *  {
        color: #0d1f10 !important;
        font-size: 0.97rem !important;
        line-height: 1.74 !important;
    }

    /* ══════════════════════════════════════════
       CHAT INPUT — solid white, full contrast
    ══════════════════════════════════════════ */
    [data-testid="stChatInput"] textarea {
        background: #ffffff !important;
        border: 2px solid #2E7D32 !important;
        border-radius: 16px !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 0.97rem !important;
        color: #0d1f10 !important;
        padding: 14px 20px !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.14) !important;
        transition: border-color 0.22s, box-shadow 0.22s;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color: #1B5E20 !important;
        box-shadow: 0 0 0 3px rgba(27,94,32,0.18), 0 4px 20px rgba(0,0,0,0.16) !important;
    }
    [data-testid="stChatInput"] textarea::placeholder { color: #4a6350 !important; font-style: italic; }
    [data-testid="stChatInput"] button {
        background: #2E7D32 !important;
        border-radius: 12px !important;
        border: none !important;
        box-shadow: 0 3px 12px rgba(46,125,50,0.5) !important;
        transition: background 0.2s, transform 0.15s !important;
    }
    [data-testid="stChatInput"] button:hover {
        background: #1B5E20 !important;
        transform: scale(1.06);
        box-shadow: 0 5px 18px rgba(27,94,32,0.55) !important;
    }
    [data-testid="stChatInput"] button svg { color: #fff !important; stroke: #fff !important; }

    /* ══════════════════════════════════════════
       VOICE CARD — solid white card
    ══════════════════════════════════════════ */
    .voice-card {
        background: #ffffff;
        border: 1.5px solid rgba(27,94,32,0.22);
        border-radius: 20px;
        padding: 22px 26px 18px;
        margin: 14px 0;
        box-shadow: 0 4px 24px rgba(0,0,0,0.16);
        position: relative;
        overflow: hidden;
        animation: pageIn 0.5s ease both;
    }
    .voice-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 4px;
        background: linear-gradient(90deg, #1B5E20, #d4a017, #1B5E20);
        border-radius: 20px 20px 0 0;
    }
    .voice-header {
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 14px;
    }
    .mic-circle {
        width: 54px; height: 54px;
        border-radius: 50%;
        background: linear-gradient(135deg, #1B5E20, #2E7D32);
        display: flex; align-items: center; justify-content: center;
        box-shadow: 0 4px 16px rgba(27,94,32,0.4), 0 0 0 0 rgba(27,94,32,0.35);
        animation: micRing 2.8s ease-in-out infinite;
        flex-shrink: 0;
        transition: transform 0.2s;
    }
    @keyframes micRing {
        0%   { box-shadow: 0 4px 16px rgba(27,94,32,0.4), 0 0 0 0 rgba(27,94,32,0.35); }
        60%  { box-shadow: 0 4px 16px rgba(27,94,32,0.4), 0 0 0 14px rgba(27,94,32,0); }
        100% { box-shadow: 0 4px 16px rgba(27,94,32,0.4), 0 0 0 0 rgba(27,94,32,0); }
    }
    .voice-info-block { flex: 1; }
    .voice-label {
        font-family: 'Playfair Display', serif;
        font-size: 1.05rem;
        font-weight: 700;
        color: #0d1f10;
        margin-bottom: 2px;
    }
    .voice-hint { font-size: 0.75rem; color: #4a6350; font-weight: 400; }

    .waveform {
        display: flex;
        align-items: center;
        gap: 3px;
        height: 28px;
        margin: 0 0 14px 68px;
    }
    .wave-bar {
        width: 3px;
        background: linear-gradient(to top, #388E3C, #1B5E20);
        border-radius: 2px;
        animation: wave 1.1s ease-in-out infinite;
    }
    .wave-bar:nth-child(1)  { animation-delay: 0.00s; }
    .wave-bar:nth-child(2)  { animation-delay: 0.10s; }
    .wave-bar:nth-child(3)  { animation-delay: 0.20s; }
    .wave-bar:nth-child(4)  { animation-delay: 0.30s; }
    .wave-bar:nth-child(5)  { animation-delay: 0.40s; }
    .wave-bar:nth-child(6)  { animation-delay: 0.30s; }
    .wave-bar:nth-child(7)  { animation-delay: 0.20s; }
    .wave-bar:nth-child(8)  { animation-delay: 0.10s; }
    .wave-bar:nth-child(9)  { animation-delay: 0.00s; }
    .wave-bar:nth-child(10) { animation-delay: 0.10s; }
    .wave-bar:nth-child(11) { animation-delay: 0.20s; }
    .wave-bar:nth-child(12) { animation-delay: 0.30s; }
    @keyframes wave {
        0%,100% { height: 4px; opacity: 0.5; }
        50%      { height: 24px; opacity: 1; }
    }

    /* Recorder widget button — solid green */
    div[data-testid="column"] button,
    [class*="stMarkdownContainer"] + div button {
        background: #2E7D32 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 10px 22px !important;
        box-shadow: 0 3px 14px rgba(46,125,50,0.42) !important;
        transition: all 0.2s !important;
        letter-spacing: 0.03em !important;
        cursor: pointer !important;
    }
    div[data-testid="column"] button:hover {
        background: #1B5E20 !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 5px 20px rgba(27,94,32,0.5) !important;
    }

    /* ══════════════════════════════════════════
       TYPING INDICATOR
    ══════════════════════════════════════════ */
    .typing-indicator {
        display: flex;
        align-items: center;
        gap: 5px;
        padding: 10px 16px;
    }
    .typing-dot {
        width: 8px; height: 8px;
        background: #2E7D32;
        border-radius: 50%;
        animation: typeBounce 1.3s ease-in-out infinite;
    }
    .typing-dot:nth-child(2) { animation-delay: 0.22s; }
    .typing-dot:nth-child(3) { animation-delay: 0.44s; }
    @keyframes typeBounce {
        0%,100% { transform: translateY(0); opacity: 0.4; }
        50%      { transform: translateY(-7px); opacity: 1; }
    }

    /* ══════════════════════════════════════════
       EXPANDER — solid white
    ══════════════════════════════════════════ */
    details {
        background: #ffffff !important;
        border: 1px solid rgba(27,94,32,0.2) !important;
        border-radius: 12px !important;
        padding: 4px 14px !important;
        box-shadow: 0 2px 12px rgba(0,0,0,0.1);
    }
    details summary { color: #4a6350 !important; font-weight: 600 !important; font-size: 0.86rem !important; cursor: pointer; }
    details summary:hover { color: #1B5E20 !important; }

    /* ══════════════════════════════════════════
       STATUS ALERTS — solid bg, strong contrast
    ══════════════════════════════════════════ */
    .stSuccess { background: #e8f5e9 !important; border-left: 4px solid #2E7D32 !important; border-radius: 10px !important; color: #0d1f10 !important; }
    .stWarning { background: #fff8e1 !important; border-left: 4px solid #d4a017 !important; border-radius: 10px !important; color: #3e2800 !important; }
    .stInfo    { background: #e8f5e9 !important; border-left: 4px solid #388E3C !important; border-radius: 10px !important; color: #1a3a1e !important; }

    /* ══════════════════════════════════════════
       DROPDOWNS — solid white
    ══════════════════════════════════════════ */
    [data-baseweb="select"] > div {
        background: #ffffff !important;
        border: 2px solid rgba(27,94,32,0.3) !important;
        border-radius: 10px !important;
        color: #0d1f10 !important;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        transition: border-color 0.2s;
    }
    [data-baseweb="select"] > div:hover { border-color: #2E7D32 !important; }
    [data-baseweb="select"] * { color: #0d1f10 !important; }

    [data-testid="stFileUploader"] {
        background: #ffffff !important;
        border: 2px dashed rgba(27,94,32,0.35) !important;
        border-radius: 12px !important;
        box-shadow: 0 2px 12px rgba(0,0,0,0.1);
    }

    /* ══════════════════════════════════════════
       SCROLLBAR & FOOTER
    ══════════════════════════════════════════ */
    ::-webkit-scrollbar { width: 5px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(27,94,32,0.35); border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: #2E7D32; }

    .agri-footer {
        text-align: center;
        padding: 18px 0 70px;
        font-size: 0.73rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #fff;
        text-shadow: 0 1px 4px rgba(0,0,0,0.5);
    }
    .agri-footer strong { color: #a5d6a7; font-weight: 700; }
    .agri-footer-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
        margin: 14px 0;
    }

    /* ═══════════════════════════════════════════
       DASHBOARD & FEATURE PAGES STYLES
    ═══════════════════════════════════════════ */
    .feature-stats {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 16px;
        margin: 24px 0;
    }
    
    .stat-card {
        background: #ffffff;
        border: 2px solid rgba(46,125,50,0.4);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(0,0,0,0.1);
    }
    
    .stat-card:hover {
        transform: translateY(-4px);
        border-color: rgba(46,125,50,0.7);
        box-shadow: 0 8px 24px rgba(46,125,50,0.25);
    }
    
    .stat-value {
        font-size: 28px;
        font-weight: 700;
        color: #1B5E20;
        margin-bottom: 8px;
    }
    
    .stat-label {
        font-size: 12px;
        color: #1B5E20;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 600;
    }

    .quick-start-card {
        background: #ffffff;
        border: 2px solid rgba(184,134,11,0.35);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(0,0,0,0.1);
    }
    
    .quick-start-card:hover {
        border-color: rgba(184,134,11,0.6);
        box-shadow: 0 8px 24px rgba(184,134,11,0.2);
        transform: translateY(-2px);
    }
    
    .qs-emoji {
        font-size: 32px;
        margin-bottom: 12px;
    }
    
    .qs-title {
        font-size: 16px;
        font-weight: 700;
        color: #1B5E20;
        margin-bottom: 8px;
    }
    
    .qs-desc {
        font-size: 13px;
        color: #2E5A2F;
        line-height: 1.5;
        font-weight: 500;
    }

    /* ═══════════════════════════════════════════
       WEATHER PAGE STYLES
    ═══════════════════════════════════════════ */
    .weather-card {
        background: #ffffff;
        border: 2px solid rgba(46,125,50,0.4);
        border-radius: 16px;
        padding: 24px;
        margin: 20px 0;
        box-shadow: 0 6px 20px rgba(0,0,0,0.1);
    }
    
    .weather-state {
        font-size: 24px;
        font-weight: 700;
        color: #1B5E20;
        margin-bottom: 16px;
    }
    
    .weather-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(100px, 1fr));
        gap: 16px;
    }
    
    .weather-item {
        background: rgba(255,255,255,0.9);
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        border: 2px solid rgba(46,125,50,0.3);
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    .weather-icon {
        font-size: 24px;
        margin-bottom: 8px;
    }
    
    .weather-value {
        font-size: 20px;
        font-weight: 700;
        color: #1B5E20;
        margin-bottom: 4px;
    }
    
    .weather-label {
        font-size: 11px;
        color: #1B5E20;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
    }

    .weather-overview-card {
        background: #ffffff;
        border: 2px solid rgba(46,125,50,0.35);
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 3px 12px rgba(0,0,0,0.09);
    }
    
    .state-name {
        font-size: 16px;
        font-weight: 700;
        color: #1B5E20;
        margin-bottom: 8px;
    }
    
    .weather-details {
        font-size: 13px;
        color: #2E5A2F;
        margin-bottom: 8px;
        font-weight: 500;
    }
    
    .alert-badge {
        font-size: 12px;
        font-weight: 700;
        color: #d32f2f;
    }

    /* ═══════════════════════════════════════════
       SCHEMES PAGE STYLES
    ═══════════════════════════════════════════ */
    .scheme-card {
        background: #ffffff;
        border: 2px solid rgba(184,134,11,0.4);
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 16px;
        transition: all 0.3s ease;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
    }
    
    .scheme-card:hover {
        border-color: rgba(184,134,11,0.6);
        box-shadow: 0 8px 24px rgba(184,134,11,0.2);
        transform: translateY(-2px);
    }
    
    .scheme-emoji {
        font-size: 32px;
        margin-bottom: 12px;
    }
    
    .scheme-name {
        font-size: 15px;
        font-weight: 700;
        color: #1B5E20;
        margin-bottom: 8px;
    }
    
    .scheme-desc {
        font-size: 12px;
        color: #2E5A2F;
        line-height: 1.5;
        font-weight: 500;
    }

    /* ═══════════════════════════════════════════
       MARKET PAGE STYLES
    ═══════════════════════════════════════════ */
    .market-card {
        background: #ffffff;
        border: 2px solid rgba(184,134,11,0.4);
        border-radius: 16px;
        padding: 24px;
        margin: 20px 0;
        box-shadow: 0 6px 20px rgba(0,0,0,0.12);
    }
    
    .market-crop {
        font-size: 20px;
        font-weight: 600;
        color: #1B5E20;
        margin-bottom: 12px;
    }
    
    .market-price {
        font-size: 36px;
        font-weight: 700;
        color: #b8860b;
        margin-bottom: 16px;
    }
    
    .market-info {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
        gap: 12px;
    }
    
    .market-item {
        background: rgba(255,255,255,0.85);
        border-radius: 8px;
        padding: 10px;
        font-size: 12px;
        color: #1B5E20;
        font-weight: 700;
        text-align: center;
        border: 2px solid rgba(184,134,11,0.25);
    }

    .price-card {
        background: #ffffff;
        border: 2px solid rgba(184,134,11,0.35);
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
        transition: all 0.3s ease;
        box-shadow: 0 3px 10px rgba(0,0,0,0.1);
    }
    
    .price-card:hover {
        border-color: rgba(184,134,11,0.6);
        box-shadow: 0 6px 20px rgba(184,134,11,0.2);
    }
    
    .price-crop {
        font-size: 16px;
        font-weight: 700;
        color: #1B5E20;
        margin-bottom: 8px;
    }
    
    .price-value {
        font-size: 20px;
        font-weight: 700;
        color: #b8860b;
        margin-bottom: 8px;
    }
    
    .price-trend {
        font-size: 13px;
        font-weight: 700;
        color: #1B5E20;
    }

    p, label, div, span { color: #0d1f10; }
    h1, h2, h3 { color: #0d1f10 !important; font-family: 'Playfair Display', serif !important; }
    button:focus, textarea:focus { outline: none !important; }

    /* Ensure all streamlit markdown elements have readable dark text */
    .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
    .stMarkdown h4, .stMarkdown strong, .stMarkdown em, .stMarkdown span {
        color: #0d1f10 !important;
    }
    /* Main content area — clean white card */
    section.main .block-container {
        background: transparent !important;
        border-radius: 0;
        padding: 0 1rem 2rem !important;
        box-shadow: none;
        overflow: visible;
    }

    /* ══════════════════════════════════════════
       WHITE CONTENT BOX — wraps all page body
       content so nothing shows on the dark photo
    ══════════════════════════════════════════ */
    .content-box {
        background: #ffffff !important;
        border-radius: 0 0 16px 16px;
        padding: 28px 32px 36px;
        margin: 0;
        box-shadow: 0 8px 40px rgba(0,0,0,0.25);
        position: relative;
        z-index: 20;
    }
    .content-box p,
    .content-box li,
    .content-box h1,
    .content-box h2,
    .content-box h3,
    .content-box h4,
    .content-box span,
    .content-box label,
    .content-box strong,
    .content-box em {
        color: #0d1f10 !important;
    }
    /* Top green accent bar on the white panel */
    .content-box-top {
        height: 5px;
        background: linear-gradient(90deg, #1B5E20 0%, #4e9066 40%, #d4a017 70%, #b8860b 100%);
        border-radius: 0;
        margin: 0;
        position: relative;
        z-index: 20;
    }

    /* ══════════════════════════════════════════
       CHAT FRAME — wraps entire chat conversation
    ══════════════════════════════════════════ */
    .chat-frame {
        background: #f8fbf8;
        border: 2px solid rgba(27,94,32,0.2);
        border-radius: 16px;
        padding: 20px;
        margin: 16px 0;
        box-shadow: inset 0 2px 8px rgba(0,0,0,0.04), 0 4px 20px rgba(0,0,0,0.08);
        min-height: 200px;
    }
    .chat-frame-header {
        display: flex;
        align-items: center;
        gap: 10px;
        padding-bottom: 14px;
        border-bottom: 1px solid rgba(27,94,32,0.12);
        margin-bottom: 16px;
    }
    .chat-frame-title {
        font-size: 0.78rem;
        font-weight: 700;
        color: #1B5E20 !important;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .chat-frame-dot {
        width: 8px; height: 8px;
        border-radius: 50%;
        background: #4caf50;
        box-shadow: 0 0 8px rgba(76,175,80,0.6);
        animation: dotPulse 2.2s ease-in-out infinite;
    }

    /* AI response box */
    .ai-response-box {
        background: #fff;
        border: 1.5px solid rgba(184,134,11,0.3);
        border-left: 4px solid #d4a017;
        border-radius: 12px;
        padding: 18px 20px;
        margin: 12px 0;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    }
    .ai-response-box * { color: #0d1f10 !important; }

    /* User query box */
    .user-query-box {
        background: #f0f7f1;
        border: 1.5px solid rgba(27,94,32,0.3);
        border-left: 4px solid #2E7D32;
        border-radius: 12px;
        padding: 18px 20px;
        margin: 12px 0;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    }
    .user-query-box * { color: #0d1f10 !important; }

    /* ══════════════════════════════════════════
       CROP / FARMER ANIMATION SCENE
    ══════════════════════════════════════════ */
    .agri-scene {
        position: relative;
        width: 100%;
        height: 130px;
        overflow: hidden;
        background: linear-gradient(180deg,
            #0a3d1a 0%,
            #0f5225 30%,
            #155c29 65%,
            #1a6b2e 85%,
            #d4edda 100%
        );
        margin: 0;
        z-index: 100;
    }
    /* Sun */
    .sc-sun {
        position: absolute; top: 8px; right: 80px;
        width: 32px; height: 32px; border-radius: 50%;
        background: radial-gradient(circle, #fde68a 30%, #facc15 70%);
        box-shadow: 0 0 18px #fde68a, 0 0 36px rgba(253,230,138,0.5);
        animation: scSunPulse 4s ease-in-out infinite;
    }
    .sc-sun::before {
        content: ''; position: absolute; inset: -8px; border-radius: 50%;
        background: repeating-conic-gradient(rgba(253,230,138,0.22) 0deg 10deg, transparent 10deg 20deg);
        animation: scSunSpin 12s linear infinite;
    }
    @keyframes scSunPulse {
        0%,100% { transform: scale(1); }
        50%      { transform: scale(1.08); box-shadow: 0 0 28px #fde68a, 0 0 56px rgba(253,230,138,0.6); }
    }
    @keyframes scSunSpin { to { transform: rotate(360deg); } }

    /* Clouds */
    .sc-cloud {
        position: absolute;
        border-radius: 50px;
        background: rgba(255,255,255,0.55);
    }
    .sc-cloud::before, .sc-cloud::after {
        content: ''; position: absolute;
        border-radius: 50%;
        background: rgba(255,255,255,0.55);
    }
    .sc-c1 { width:68px; height:18px; top:12px; animation: scCloud 18s linear infinite; left:-80px; }
    .sc-c1::before { width:26px; height:26px; top:-13px; left:10px; }
    .sc-c1::after  { width:18px; height:18px; top:-9px; left:30px; }
    .sc-c2 { width:88px; height:20px; top:5px; animation: scCloud 26s linear infinite 7s; left:-120px; opacity:.65; }
    .sc-c2::before { width:30px; height:30px; top:-15px; left:13px; }
    .sc-c2::after  { width:22px; height:22px; top:-11px; left:42px; }
    @keyframes scCloud { from{left:-130px;} to{left:110%;} }

    /* Bird */
    .sc-bird { position:absolute; animation: scBird linear infinite; opacity:.85; }
    .sc-b1 { top:18px; animation-duration:14s; animation-delay:2s; }
    .sc-b2 { top:28px; animation-duration:20s; animation-delay:8s; opacity:.5; }
    @keyframes scBird { from{left:110%;} to{left:-40px;} }

    /* Wheat field */
    .sc-wheat-field {
        position: absolute; bottom: 0;
        display: flex; align-items: flex-end;
    }
    .sc-stalk { display:flex; flex-direction:column; align-items:center; width:16px; transform-origin: bottom center; }
    .sc-head {
        width:7px; border-radius:50% 50% 0 0 / 60% 60% 0 0;
        background: linear-gradient(to top, #d97706, #fbbf24);
        position: relative;
    }
    .sc-head::before,.sc-head::after {
        content:''; position:absolute; width:5px; border-radius:50%;
        background: linear-gradient(to top, #b45309, #fcd34d);
    }
    .sc-head::before { top:4px; left:-4px; height:8px; transform:rotate(-25deg); }
    .sc-head::after  { top:4px; right:-4px; height:8px; transform:rotate(25deg); }
    .sc-stem { width:2px; border-radius:1px; background:linear-gradient(to top, #365314, #a3e635); }

    /* 20 sway delays */
    .ss0  { animation: scSway 3.0s ease-in-out infinite 0.00s; }
    .ss1  { animation: scSway 3.2s ease-in-out infinite 0.15s; }
    .ss2  { animation: scSway 2.8s ease-in-out infinite 0.30s; }
    .ss3  { animation: scSway 3.1s ease-in-out infinite 0.10s; }
    .ss4  { animation: scSway 2.9s ease-in-out infinite 0.25s; }
    .ss5  { animation: scSway 3.3s ease-in-out infinite 0.40s; }
    .ss6  { animation: scSway 3.0s ease-in-out infinite 0.50s; }
    .ss7  { animation: scSway 2.7s ease-in-out infinite 0.65s; }
    .ss8  { animation: scSway 3.1s ease-in-out infinite 0.20s; }
    .ss9  { animation: scSway 3.4s ease-in-out infinite 0.55s; }
    .ss10 { animation: scSway 2.8s ease-in-out infinite 0.70s; }
    .ss11 { animation: scSway 3.0s ease-in-out infinite 0.35s; }
    .ss12 { animation: scSway 3.2s ease-in-out infinite 0.05s; }
    .ss13 { animation: scSway 2.9s ease-in-out infinite 0.45s; }
    .ss14 { animation: scSway 3.1s ease-in-out infinite 0.20s; }
    .ss15 { animation: scSway 2.8s ease-in-out infinite 0.60s; }
    .ss16 { animation: scSway 3.3s ease-in-out infinite 0.80s; }
    .ss17 { animation: scSway 3.0s ease-in-out infinite 0.15s; }
    .ss18 { animation: scSway 2.7s ease-in-out infinite 0.90s; }
    .ss19 { animation: scSway 3.1s ease-in-out infinite 0.35s; }
    @keyframes scSway {
        0%,100% { transform: rotate(0deg); }
        30%      { transform: rotate(5deg); }
        70%      { transform: rotate(-5deg); }
    }

    /* Farmer */
    .sc-farmer {
        position: absolute; bottom: 10px;
        animation: scFarmerWalk 16s linear infinite;
        filter: drop-shadow(0 3px 6px rgba(0,0,0,0.6));
    }
    @keyframes scFarmerWalk { from{left:-70px;} to{left:110%;} }

    /* Ground strip at base of scene */
    .sc-ground {
        position:absolute; bottom:0; left:0; right:0; height:20px;
        background: linear-gradient(180deg, rgba(20,90,30,0) 0%, #d4edda 100%);
    }
    </style>
    """, unsafe_allow_html=True)


def render_sidebar(default_documents):
    """Render sidebar with controls"""
    st.sidebar.markdown("""
        <div class="sb-brand">
            <div class="sb-brand-logo">
                <div class="sb-brand-icon">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none"
                         stroke="#a8d5b5" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>
                        <polyline points="9 22 9 12 15 12 15 22"/>
                    </svg>
                </div>
                <div class="sb-brand-name">AgriSahai</div>
            </div>
            <div class="sb-brand-tagline">Farmer Call Centre Assistant</div>
        </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("<div class='sb-section-head'>Language</div>", unsafe_allow_html=True)

    language = st.sidebar.selectbox(
        "Select Language",
        ["English", "Telugu", "Hindi"],
        label_visibility="collapsed"
    )

    # Language pills — active one highlights
    pills_html = '<div class="lang-display">'
    for lang, code in [("English", "EN"), ("Telugu", "TE"), ("Hindi", "HI")]:
        active = "active" if lang == language else ""
        pills_html += f'<span class="lang-pill {active}">{code} · {lang}</span>'
    pills_html += '</div>'
    st.sidebar.markdown(pills_html, unsafe_allow_html=True)

    st.sidebar.markdown("<div class='sb-section-head'>Model</div>", unsafe_allow_html=True)

    model_choice = st.sidebar.selectbox(
        "Groq Model",
        ["llama-3.1-8b-instant", "mixtral-8x7b-32768", "llama-3.2-1b-preview"],
        label_visibility="collapsed"
    )

    st.sidebar.markdown("<div class='sb-section-head'>Parameters</div>", unsafe_allow_html=True)

    temperature = st.sidebar.slider("Response Creativity", 0.0, 1.0, 0.4)
    top_k = st.sidebar.slider("FAISS Context Docs", 1, 5, 2)

    voice_output = st.sidebar.checkbox("Enable Voice Output", value=False)

    st.sidebar.markdown("---")

    st.sidebar.markdown("<div class='sb-section-head'>Actions</div>", unsafe_allow_html=True)

    if st.sidebar.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

    if st.sidebar.button("Export Chat to CSV"):
        if "messages" in st.session_state and len(st.session_state.messages) > 0:
            chat_data = []
            for msg in st.session_state.messages:
                chat_data.append({
                    "role": msg["role"],
                    "message": msg["content"],
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
            df = pd.DataFrame(chat_data)
            df.to_csv("kisansahai_chat.csv", index=False)
            st.sidebar.success("Saved: kisansahai_chat.csv")
        else:
            st.sidebar.warning("No conversation to export.")

    st.sidebar.markdown("---")
    st.sidebar.info("Upload a PDF to expand the agriculture knowledge base.")
    uploaded_pdf = st.sidebar.file_uploader("Upload Agriculture PDF", type=["pdf"])

    documents = default_documents.copy()

    if uploaded_pdf:
        pdf_text = extract_pdf_text(uploaded_pdf)
        pdf_chunks = chunk_text(pdf_text)
        if len(pdf_chunks) > 0:
            documents.extend(pdf_chunks)
            st.sidebar.success(f"PDF loaded — {len(pdf_chunks)} chunks indexed")
        else:
            st.sidebar.warning("PDF has no readable text.")

    st.sidebar.markdown("---")
    st.sidebar.markdown("<div class='sb-section-head'>Navigation</div>", unsafe_allow_html=True)
    
    menu = st.sidebar.radio(
        "Choose Section",
        ["Crop Advisory Chat", "Dashboard", "Weather Alerts", "Govt Schemes", "Market Prices"],
        label_visibility="collapsed"
    )

    return language, model_choice, temperature, top_k, voice_output, documents, menu


def _make_wheat(n, offset=0):
    """Generate n wheat stalks with staggered sway classes."""
    sizes = [
        (62,13),(74,16),(58,12),(70,15),(54,11),(78,16),(64,14),(68,15),
        (56,12),(76,16),(60,13),(66,14),(52,11),(72,15),(80,16),(58,13),
        (70,14),(62,12),(74,15),(66,13),
    ]
    html = ""
    for i in range(n):
        sh, hh = sizes[(i + offset) % len(sizes)]
        html += (
            f'<div class="sc-stalk ss{i % 20}">'
            f'<div class="sc-head" style="height:{hh}px;"></div>'
            f'<div class="sc-stem" style="height:{sh}px;"></div>'
            f'</div>'
        )
    return html


def render_header():
    """
    Render the animated hero header with crop scene animation.
    Opens the white content-box div — every page MUST call _close_content_box()
    at the end so the white background covers everything below.
    """
    wheat_l = _make_wheat(22, 0)
    wheat_r = _make_wheat(14, 7)

    st.markdown(f"""
    <!-- ═══ HERO — floats over the dark photo ═══ -->
    <div class="agri-header">
        <div class="agri-badge">
            <div class="agri-badge-dot"></div>
            Government of India &nbsp;·&nbsp; AI-Powered Farmer Support
        </div>
        <div class="agri-emblem">
            <svg width="30" height="30" viewBox="0 0 24 24" fill="none"
                 stroke="#ffffff" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="10"/>
                <path d="M12 2v4M12 18v4M2 12h4M18 12h4
                         M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83
                         M19.07 4.93l-2.83 2.83M7.76 16.24l-2.83 2.83"/>
                <circle cx="12" cy="12" r="3" fill="rgba(255,255,255,0.25)"/>
            </svg>
        </div>
        <div class="agri-title">
            AgriSahai &mdash; <span class="agri-title-accent">Farmer Call Centre</span> Assistant
        </div>
        <div class="agri-gold-divider"></div>
        <div class="agri-tags">
            <span class="agri-tag">Conversational AI</span>
            <span class="agri-tag">PDF Knowledge Base</span>
            <span class="agri-tag">Voice I/O</span>
            <span class="agri-tag">Neural TTS</span>
        </div>
    </div>

    <!-- ═══ ANIMATED CROP / FARMER SCENE ═══ -->
    <div class="agri-scene">
        <!-- Sun with spinning rays -->
        <div class="sc-sun"></div>
        <!-- Drifting clouds -->
        <div class="sc-cloud sc-c1"></div>
        <div class="sc-cloud sc-c2"></div>
        <!-- Birds flying right→left -->
        <div class="sc-bird sc-b1">
            <svg width="22" height="9" viewBox="0 0 22 9" fill="none">
                <path d="M0 6Q5.5 0 11 3.5Q16.5 7 22 1" stroke="rgba(255,255,255,0.8)" stroke-width="1.4" fill="none" stroke-linecap="round"/>
            </svg>
        </div>
        <div class="sc-bird sc-b2">
            <svg width="16" height="7" viewBox="0 0 16 7" fill="none">
                <path d="M0 5Q4 0 8 2.5Q12 5 16 1" stroke="rgba(255,255,255,0.5)" stroke-width="1.2" fill="none" stroke-linecap="round"/>
            </svg>
        </div>
        <!-- Left wheat field -->
        <div class="sc-wheat-field" style="left:0;width:62%;">{wheat_l}</div>
        <!-- Right wheat field -->
        <div class="sc-wheat-field" style="right:0;width:36%;">{wheat_r}</div>
        <!-- Walking farmer -->
        <div class="sc-farmer">
            <svg width="38" height="72" viewBox="0 0 38 72" fill="none" xmlns="http://www.w3.org/2000/svg">
                <!-- Hat brim -->
                <ellipse cx="19" cy="11" rx="15" ry="4.5" fill="#92400e"/>
                <!-- Hat crown -->
                <rect x="11" y="7" width="16" height="7" rx="3.5" fill="#b45309"/>
                <rect x="11" y="12.5" width="16" height="2" fill="#78350f" opacity="0.5"/>
                <!-- Head -->
                <circle cx="19" cy="20" r="7.5" fill="#fde68a"/>
                <!-- Eyes -->
                <circle cx="16.5" cy="19" r="1.1" fill="#78350f"/>
                <circle cx="21.5" cy="19" r="1.1" fill="#78350f"/>
                <!-- Smile -->
                <path d="M16 23 Q19 25.5 22 23" stroke="#78350f" stroke-width="1.2" fill="none" stroke-linecap="round"/>
                <!-- Moustache -->
                <path d="M16.5 21.5 Q19 22.8 21.5 21.5" stroke="#78350f" stroke-width="1" fill="none" stroke-linecap="round"/>
                <!-- Kurta body -->
                <rect x="12" y="27" width="14" height="21" rx="5" fill="#1B5E20"/>
                <path d="M19 27 L19 33" stroke="#166534" stroke-width="1.5" stroke-linecap="round"/>
                <!-- Left leg (animated) -->
                <rect x="12" y="46" width="6" height="19" rx="3" fill="#e5e7eb">
                    <animateTransform attributeName="transform" type="rotate"
                        values="9 15 46;-9 15 46;9 15 46" dur="0.56s" repeatCount="indefinite"/>
                </rect>
                <!-- Right leg (animated, offset) -->
                <rect x="20" y="46" width="6" height="19" rx="3" fill="#e5e7eb">
                    <animateTransform attributeName="transform" type="rotate"
                        values="-9 23 46;9 23 46;-9 23 46" dur="0.56s" repeatCount="indefinite"/>
                </rect>
                <!-- Left arm + sickle (animated) -->
                <g>
                    <animateTransform attributeName="transform" type="rotate"
                        values="13 12 30;-13 12 30;13 12 30" dur="0.56s" repeatCount="indefinite"/>
                    <line x1="12" y1="30" x2="2" y2="43" stroke="#fde68a" stroke-width="2.8" stroke-linecap="round"/>
                    <path d="M2 43 Q-4 35 2 28" stroke="#c4b5fd" stroke-width="2.2" fill="none" stroke-linecap="round"/>
                    <line x1="2" y1="28" x2="6" y2="31" stroke="#c4b5fd" stroke-width="1.5" stroke-linecap="round"/>
                </g>
                <!-- Right arm (animated, offset) -->
                <g>
                    <animateTransform attributeName="transform" type="rotate"
                        values="-13 26 30;13 26 30;-13 26 30" dur="0.56s" repeatCount="indefinite"/>
                    <line x1="26" y1="30" x2="36" y2="41" stroke="#fde68a" stroke-width="2.8" stroke-linecap="round"/>
                </g>
            </svg>
        </div>
        <!-- Ground fade to white -->
        <div class="sc-ground"></div>
    </div>

    <!-- ═══ WHITE CONTENT BOX STARTS HERE ═══
         Every Streamlit element rendered after this
         sits on solid white — nothing bleeds to photo. -->
    <div class="content-box-top"></div>
    <div class="content-box">
    """, unsafe_allow_html=True)


def _close_content_box():
    """Close the white content-box div opened by render_header()."""
    st.markdown("</div>", unsafe_allow_html=True)


def render_chat_history():
    """Display chat history"""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    st.markdown("""
        <div class="chat-frame">
            <div class="chat-frame-header">
                <div class="chat-frame-dot"></div>
                <div class="chat-frame-title">Conversation</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


def render_voice_input():
    """Render voice input section"""
    st.markdown("""
        <div class="voice-card">
            <div class="voice-header">
                <div class="mic-circle">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none"
                         stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="9" y="2" width="6" height="12" rx="3"/>
                        <path d="M5 10a7 7 0 0 0 14 0"/>
                        <line x1="12" y1="19" x2="12" y2="22"/>
                        <line x1="8" y1="22" x2="16" y2="22"/>
                    </svg>
                </div>
                <div class="voice-info-block">
                    <div class="voice-label">Voice Input</div>
                    <div class="voice-hint">Speak in English, Telugu, or Hindi</div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.info("📌 **Allow browser microphone access when prompted** | Click buttons below to record")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        audio = mic_recorder(
            start_prompt="🎤 Start Recording",
            stop_prompt="⏹️ Stop Recording",
            key="recorder"
        )
    
    with col2:
        st.markdown("**Status:**")
        if audio:
            st.success("✓ Audio recorded")
        else:
            st.caption("Waiting for recording...")

    voice_query = None
    if audio:
        if "bytes" in audio:
            st.info("⏳ Processing audio...")
            with st.spinner("Converting audio & recognizing speech..."):
                voice_query = speech_to_text(audio["bytes"])
            
            # Show result with appropriate styling
            if voice_query.startswith("❌"):
                st.error(voice_query)
            else:
                st.success(f"✅ Transcribed: **{voice_query}**")
        else:
            st.warning("⚠️ No audio data received")

    return voice_query


def render_text_input():
    """Render text input section"""
    user_query = st.chat_input("Ask your farming question in any language...")
    return user_query


def process_query(final_query, client, index, documents, embed_model, language,
                  model_choice, temperature, top_k, voice_output):
    """Process user query and display response"""

    st.session_state.messages.append({"role": "user", "content": final_query})

    with st.chat_message("user"):
        st.markdown(final_query)

    with st.chat_message("assistant"):
        typing_placeholder = st.empty()
        typing_placeholder.markdown("""
            <div class="typing-indicator">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
        """, unsafe_allow_html=True)

        context, retrieved_docs = search_documents(
            final_query, index, documents, embed_model, top_k
        )
        prompt = build_prompt(context, final_query, language)
        response = generate_response(client, prompt, model_choice, temperature)
        typing_placeholder.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

    if voice_output:
        voice = get_voice_for_language(language)
        mp3_path = asyncio.run(generate_tts(response, voice))
        st.audio(mp3_path, format="audio/mp3")

    with st.expander("Retrieved Context Used"):
        st.write(context)


def render_footer():
    """Render page footer"""
    st.markdown("""
        <div class="agri-footer-divider"></div>
        <div class="agri-footer">
            <strong>AgriSahai AI</strong> &nbsp;|&nbsp; Farmer Support Call Centre
            &nbsp;·&nbsp; Groq LLM &nbsp;·&nbsp; FAISS Vector Search &nbsp;·&nbsp; Edge Neural TTS
        </div>
    """, unsafe_allow_html=True)


# ==================== DASHBOARD PAGE ====================
def dashboard_page():
    """Render dashboard with feature overview and quick access"""
    render_header()
    
    st.markdown("""
        <div class="feature-stats">
            <div class="stat-card">
                <div class="stat-value">4</div>
                <div class="stat-label">Core Features</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">+9</div>
                <div class="stat-label">Knowledge Base Docs</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">5</div>
                <div class="stat-label">States Covered</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">7</div>
                <div class="stat-label">Crop Types</div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🚀 Quick Start")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="quick-start-card">
            <div class="qs-emoji">💬</div>
            <div class="qs-title">Crop Advisory Chat</div>
            <div class="qs-desc">Ask questions about crop diseases, pests, irrigation & fertilizers</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="quick-start-card">
            <div class="qs-emoji">🌦️</div>
            <div class="qs-title">Weather Alerts</div>
            <div class="qs-desc">Get weather-based recommendations for your region</div>
        </div>
        """, unsafe_allow_html=True)
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("""
        <div class="quick-start-card">
            <div class="qs-emoji">🏛️</div>
            <div class="qs-title">Govt Schemes</div>
            <div class="qs-desc">Discover subsidies and support schemes for farmers</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="quick-start-card">
            <div class="qs-emoji">💰</div>
            <div class="qs-title">Market Prices</div>
            <div class="qs-desc">Check crop prices, trends & best time to sell</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 📋 Features Overview")
    
    st.markdown("""
    **🌾 Crop Advisory Chat**
    - Get personalized guidance for your crops
    - Ask about diseases, pests, irrigation & fertilizers
    - Voice input in English, Telugu, or Hindi
    - Receive detailed, actionable advice
    
    **🌦️ Weather Alerts**
    - Real-time weather data for your region
    - Weather-based farming recommendations
    - Drainage and water management tips
    - Pesticide spray schedule based on weather
    
    **🏛️ Government Schemes**
    - Discover available subsidies and schemes
    - Eligibility criteria and application process
    - Customized based on farmer type and crop
    - Support for small, marginal, medium & large farmers
    
    **💰 Market Prices**
    - Current market prices for major crops
    - Price trends and market analysis
    - Best time to sell your produce
    - Mandi vs eNAM comparison & tips
    """)
    
    st.markdown("---")
    
    st.markdown("### 📱 Features")
    
    features_col1, features_col2, features_col3 = st.columns(3)
    
    with features_col1:
        st.markdown("""
        **🎙️ Voice Input**
        Speak your questions in your preferred language
        
        **🔊 Voice Output**
        Listen to responses in your language
        """)
    
    with features_col2:
        st.markdown("""
        **📄 PDF Upload**
        Add your own agriculture documents
        
        **🔍 Knowledge Base**
        Search through indexed documents
        """)
    
    with features_col3:
        st.markdown("""
        **📥 Export Reports**
        Download chat as PDF report
        
        **💾 Save Chats**
        Export conversations as CSV
        """)

    render_footer()
    _close_content_box()


# ==================== WEATHER ALERTS PAGE ====================
def weather_alert_page(client, language, model_choice):
    """Render weather alerts page with state-based recommendations"""
    render_header()
    
    WEATHER_DATA = {
        "Telangana": {"temp": 33, "rain": 20, "wind": 12, "alert": "Normal"},
        "Andhra Pradesh": {"temp": 34, "rain": 15, "wind": 10, "alert": "Heatwave Risk"},
        "Karnataka": {"temp": 30, "rain": 40, "wind": 15, "alert": "Rain Alert"},
        "Tamil Nadu": {"temp": 35, "rain": 10, "wind": 9, "alert": "High Heat"},
        "Maharashtra": {"temp": 31, "rain": 35, "wind": 18, "alert": "Rain Alert"}
    }
    
    st.markdown("## 🌦️ Weather Alerts & Recommendations")
    st.markdown("*Weather-based irrigation and crop protection advice*")
    st.markdown("---")
    
    col1, col2 = st.columns([1.5, 1])
    
    with col1:
        state = st.selectbox("📍 Select State", list(WEATHER_DATA.keys()), key="state_select")
        crop = st.selectbox("🌾 Crop", ["Rice", "Cotton", "Chilli", "Maize", "Tomato", "Wheat", "Sugarcane"], key="crop_select")
    
    with col2:
        st.markdown("")
        st.markdown("")
    
    weather = WEATHER_DATA[state]
    
    # Weather display card
    st.markdown(f"""
    <div class="weather-card">
        <div class="weather-state">{state}</div>
        <div class="weather-grid">
            <div class="weather-item">
                <div class="weather-icon">🌡️</div>
                <div class="weather-value">{weather['temp']}°C</div>
                <div class="weather-label">Temperature</div>
            </div>
            <div class="weather-item">
                <div class="weather-icon">🌧️</div>
                <div class="weather-value">{weather['rain']}%</div>
                <div class="weather-label">Rain Chance</div>
            </div>
            <div class="weather-item">
                <div class="weather-icon">💨</div>
                <div class="weather-value">{weather['wind']} km/h</div>
                <div class="weather-label">Wind Speed</div>
            </div>
            <div class="weather-item">
                <div class="weather-icon">🚨</div>
                <div class="weather-value">{weather['alert']}</div>
                <div class="weather-label">Alert</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    if st.button("🧠 Get Weather-Based Advisory", key="weather_advisory_btn"):
        with st.spinner("Generating weather-based advisory..."):
            prompt = f"""
You are AgriSahai AI, an expert agricultural advisor.

Weather Data:
State: {state}
Temperature: {weather['temp']}°C
Rain chance: {weather['rain']}%
Wind speed: {weather['wind']} km/h
Alert: {weather['alert']}

Crop: {crop}

Provide detailed weather-based advisory covering:
1. Irrigation Schedule - When and how much to water based on current weather
2. Pesticide Application - Best time to spray (avoid if rain expected)
3. Crop Protection - Actions to protect from adverse weather
4. Water Management - Drainage or conservation tips based on rain forecast

Format your response with clear sections and bullet points.
Be specific with timings and quantities.
Mention precautions for the current weather alert.

Reply ONLY in {language}.
Keep responses practical and actionable.
"""
            
            response = generate_response(client, prompt, model_choice, 0.3)
            st.markdown("### ✅ Weather-Based Advisory")
            st.markdown(f'<div class="ai-response-box">{response}</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 📍 All States Weather Overview")
    
    weather_cols = st.columns(2)
    
    for idx, (state_name, state_data) in enumerate(WEATHER_DATA.items()):
        with weather_cols[idx % 2]:
            alert_color = "#ff6b6b" if "Alert" in state_data['alert'] or "Risk" in state_data['alert'] else "##51cf66"
            st.markdown(f"""
            <div class="weather-overview-card">
                <div class="state-name">{state_name}</div>
                <div class="weather-details">
                    🌡️ {state_data['temp']}°C | 🌧️ {state_data['rain']}% | 💨 {state_data['wind']} km/h
                </div>
                <div class="alert-badge" style="color: {alert_color};">🚨 {state_data['alert']}</div>
            </div>
            """, unsafe_allow_html=True)

    render_footer()
    _close_content_box()


# ==================== GOVT SCHEMES PAGE ====================
def govt_scheme_page(client, language, model_choice):
    """Render government schemes finder page"""
    render_header()
    
    WEATHER_DATA = {
        "Telangana": {"temp": 33, "rain": 20, "wind": 12, "alert": "Normal"},
        "Andhra Pradesh": {"temp": 34, "rain": 15, "wind": 10, "alert": "Heatwave Risk"},
        "Karnataka": {"temp": 30, "rain": 40, "wind": 15, "alert": "Rain Alert"},
        "Tamil Nadu": {"temp": 35, "rain": 10, "wind": 9, "alert": "High Heat"},
        "Maharashtra": {"temp": 31, "rain": 35, "wind": 18, "alert": "Rain Alert"}
    }
    
    st.markdown("## 🏛️ Government Schemes & Subsidies")
    st.markdown("*Find subsidies and schemes available for Indian farmers*")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        state = st.selectbox("📍 Select State", list(WEATHER_DATA.keys()), key="scheme_state")
    
    with col2:
        farmer_type = st.selectbox("👨‍🌾 Farmer Type", ["Small Farmer", "Marginal Farmer", "Medium Farmer", "Large Farmer"], key="farmer_type_select")
    
    with col3:
        crop_focus = st.selectbox("🌱 Crop Focus", ["Rice", "Cotton", "Chilli", "Maize", "Tomato", "Any"], key="crop_focus_select")
    
    st.markdown("---")
    
    if st.button("🔍 Find Schemes", key="find_schemes_btn"):
        with st.spinner("Searching for available schemes..."):
            prompt = f"""
You are AgriSahai AI, an expert agriculture advisor.

State: {state}
Farmer Type: {farmer_type}
Crop Focus: {crop_focus}

Suggest top 5-7 government schemes that are applicable.

For each scheme, provide:
- Scheme Name
- Main Benefit / Subsidy Amount
- Eligibility Criteria
- Required Documents
- How to Apply
- Application Period

Format with clear headings and bullet points.
The information should be practical and current.

Reply ONLY in {language}.
End with: For more details, visit your nearest agricultural office or state government agriculture department website.
"""
            
            response = generate_response(client, prompt, model_choice, 0.3)
            
            st.markdown("### 💡 Available Schemes")
            st.markdown(f'<div class="ai-response-box">{response}</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 📋 Common Government Schemes")
    
    schemes = [
        {
            "name": "PM-KISAN",
            "desc": "₹6000 per year income support to eligible farmers",
            "emoji": "💰"
        },
        {
            "name": "Pradhan Mantri Fasal Bima Yojana",
            "desc": "Crop insurance against natural calamities and pests",
            "emoji": "🛡️"
        },
        {
            "name": "Soil Health Card Scheme",
            "desc": "Soil testing and fertilizer recommendations",
            "emoji": "🧪"
        },
        {
            "name": "Kisan Credit Card",
            "desc": "Low-interest loans for crop cultivation",
            "emoji": "💳"
        },
        {
            "name": "PM-KUSUM Scheme",
            "desc": "Subsidies for solar pump installation",
            "emoji": "☀️"
        },
        {
            "name": "eNAM",
            "desc": "National Agriculture Market for better crop prices",
            "emoji": "📱"
        }
    ]
    
    scheme_cols = st.columns(2)
    
    for idx, scheme in enumerate(schemes):
        with scheme_cols[idx % 2]:
            st.markdown(f"""
            <div class="scheme-card">
                <div class="scheme-emoji">{scheme['emoji']}</div>
                <div class="scheme-name">{scheme['name']}</div>
                <div class="scheme-desc">{scheme['desc']}</div>
            </div>
            """, unsafe_allow_html=True)

    render_footer()
    _close_content_box()


# ==================== MARKET PRICES PAGE ====================
def market_price_page(client, language, model_choice):
    """Render market prices and selling advisory page"""
    render_header()
    
    MARKET_DATA = {
        "Rice": {"price": 2300, "unit": "Quintal", "trend": "⬆️ Rising"},
        "Cotton": {"price": 7200, "unit": "Quintal", "trend": "⬇️ Slight Drop"},
        "Chilli": {"price": 14500, "unit": "Quintal", "trend": "⬆️ High Demand"},
        "Maize": {"price": 2100, "unit": "Quintal", "trend": "➡️ Stable"},
        "Tomato": {"price": 1800, "unit": "Quintal", "trend": "⬇️ Falling"},
        "Wheat": {"price": 2500, "unit": "Quintal", "trend": "➡️ Stable"},
        "Sugarcane": {"price": 350, "unit": "Per Ton", "trend": "➡️ Stable"}
    }
    
    WEATHER_DATA = {
        "Telangana": {"temp": 33, "rain": 20, "wind": 12, "alert": "Normal"},
        "Andhra Pradesh": {"temp": 34, "rain": 15, "wind": 10, "alert": "Heatwave Risk"},
        "Karnataka": {"temp": 30, "rain": 40, "wind": 15, "alert": "Rain Alert"},
        "Tamil Nadu": {"temp": 35, "rain": 10, "wind": 9, "alert": "High Heat"},
        "Maharashtra": {"temp": 31, "rain": 35, "wind": 18, "alert": "Rain Alert"}
    }
    
    st.markdown("## 💰 Market Prices & Selling Advisory")
    st.markdown("*Best time to sell + storage tips + profit guidance*")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        crop = st.selectbox("🌾 Select Crop", list(MARKET_DATA.keys()), key="market_crop")
    
    with col2:
        state = st.selectbox("📍 Select State", list(WEATHER_DATA.keys()), key="market_state")
    
    with col3:
        quantity = st.number_input("📦 Quantity (Quintals)", 1.0, 500.0, 10.0, key="quantity_input")
    
    st.markdown("---")
    
    # Market info card
    market = MARKET_DATA[crop]
    base_price = market["price"]
    unit = market["unit"]
    trend = market["trend"]
    
    st.markdown(f"""
    <div class="market-card">
        <div class="market-crop">{crop}</div>
        <div class="market-price">₹{base_price} / {unit}</div>
        <div class="market-info">
            <div class="market-item">📊 {trend}</div>
            <div class="market-item">📦 {quantity:.1f} {unit}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Calculate expected earnings
    if unit == "Quintal":
        total_earn = base_price * quantity
    else:
        total_earn = base_price * quantity / 1
    
    st.info(f"💵 **Estimated Revenue**: ₹{total_earn:,.0f}")
    
    st.markdown("---")
    
    if st.button("🧠 Get Selling Advice", key="market_advisory_btn"):
        with st.spinner("Generating market advisory..."):
            prompt = f"""
You are AgriSahai AI, an expert in agriculture market.

Market Information:
State: {state}
Crop: {crop}
Quantity: {quantity:.1f} {unit}
Current Price: ₹{base_price} per {unit}
Price Trend: {trend}

Provide comprehensive selling advice covering:
1. Best Time to Sell - Based on price trends and seasonal factors
2. Storage Tips - How to store if waiting for better prices
3. Negotiation Tips - How to negotiate at mandi
4. Mandi vs eNAM - Comparison and recommendations
5. Value Addition - Any processing options to increase value
6. Market Insights - Other markets to consider
7. Risk Management - Storage losses to avoid

Format with clear sections and bullet points.
Be specific and practical.

Reply ONLY in {language}.
End with: 🌱 For real-time prices, check eNAM website or your nearest mandi.
"""
            
            response = generate_response(client, prompt, model_choice, 0.3)
            
            st.markdown("### 💡 Market Selling Advisory")
            st.markdown(f'<div class="ai-response-box">{response}</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 📈 All Crop Prices")
    
    price_cols = st.columns(2)
    
    for idx, (crop_name, crop_data) in enumerate(MARKET_DATA.items()):
        with price_cols[idx % 2]:
            st.markdown(f"""
            <div class="price-card">
                <div class="price-crop">{crop_name}</div>
                <div class="price-value">₹{crop_data['price']} / {crop_data['unit']}</div>
                <div class="price-trend">{crop_data['trend']}</div>
            </div>
            """, unsafe_allow_html=True)

    render_footer()
    _close_content_box()