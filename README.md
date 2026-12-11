# AgriSahai

AgriSahai is a Streamlit-based agricultural assistant for farmers and call-centre operators. It combines RAG-powered crop advisory, multilingual text and voice interaction, PDF knowledge uploads, government scheme guidance, weather recommendations, and market selling insights.

## Features

- **Crop Advisory Chat** - Ask questions about crop diseases, pests, irrigation, fertilizers, and soil management.
- **RAG Knowledge Base** - Searches indexed agriculture documents with FAISS and a Sentence Transformers embedding model.
- **PDF Support** - Upload agriculture PDFs to extend the knowledge base.
- **Voice Input** - Record questions in English, Telugu, or Hindi.
- **Voice Output** - Listen to generated answers through Microsoft Edge neural text-to-speech.
- **Weather Advisory** - Generate irrigation, pesticide, and crop-protection guidance for selected Indian states.
- **Government Schemes** - Find scheme suggestions based on state, farmer type, and crop focus.
- **Market Advisory** - Review sample crop prices and generate selling, storage, and market guidance.
- **Chat Export** - Clear conversations or export chat history as CSV.

## Technology Stack

- Python
- Streamlit
- Groq API
- Sentence Transformers
- FAISS
- Google Speech Recognition
- Edge TTS
- PyPDF
- Pandas

## Prerequisites

- Python 3.9 or newer
- A [Groq API key](https://console.groq.com/)
- Internet access for Groq, model downloads, speech recognition, and text-to-speech
- FFmpeg for reliable voice audio conversion

## Installation

Clone the repository:

```bash
git clone https://github.com/varshikreddy4449-sudo/AGRISAHAY.git
cd AGRISAHAY
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

On Windows, activate it with:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install FFmpeg and ensure it is available on your `PATH`:

- Windows: `winget install Gyan.FFmpeg`
- macOS: `brew install ffmpeg`
- Ubuntu/Debian: `sudo apt install ffmpeg`

## Configuration

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Keep your API key private and never commit `.env` to source control.

## Running the Application

Start the Streamlit app:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

To profile startup and component loading:

```bash
streamlit run performance_profile.py
```

To test Groq connectivity directly:

```bash
python test_groq.py
```

## Using the App

1. Select **English**, **Telugu**, or **Hindi** in the sidebar.
2. Choose a Groq model and adjust temperature or FAISS context depth.
3. Upload a PDF to add it to the crop advisory knowledge base.
4. Type a farming question or use the microphone recorder.
5. Enable voice output to hear the response.
6. Use the sidebar navigation for dashboard, weather, schemes, or market information.

## Project Structure

```text
app.py                     Streamlit entry point and page routing
frontend/ui.py             Interface, navigation, and page components
backend/llm.py             Groq client and prompt generation
backend/embedding.py       Sentence Transformer and FAISS retrieval
backend/audio.py           Speech recognition and text-to-speech
backend/pdf_handler.py     PDF extraction and text chunking
performance_profile.py     Startup performance profiler
PERFORMANCE_OPTIMIZATION.md
                           Performance notes and benchmark guidance
```

## Data and Service Notes

- The default crop knowledge base is embedded in `app.py`.
- Uploaded PDFs are processed into 400-word chunks before indexing.
- The application uses Google Speech Recognition for voice-to-text and Edge TTS for voice output.
- Weather, market, and government-scheme pages currently use included demo data or Groq-generated guidance. Verify live prices, weather forecasts, eligibility, subsidy amounts, and application deadlines with official sources before acting on them.

## Troubleshooting

- **`GROQ_API_KEY not found`**: Confirm `.env` is in the project root and contains a valid key.
- **FFmpeg not found**: Install FFmpeg and restart the terminal or application.
- **Microphone unavailable**: Allow browser microphone permission and use a supported browser.
- **Speech recognition fails**: Check internet connectivity and speak clearly in the selected language.
- **Slow first startup**: The Sentence Transformer model and dependencies may take time to download and initialize.

## License

No license has been declared for this repository. Add a license before using or distributing the project under an open-source license.
