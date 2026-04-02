"""
Audio Processing - Speech to Text & Text to Speech
"""
import os
import tempfile
import asyncio
import io
import subprocess
import speech_recognition as sr
from pydub import AudioSegment
import edge_tts
import shutil


def _check_ffmpeg_installed():
    """Check if ffmpeg is installed and accessible"""
    return shutil.which("ffmpeg") is not None


def speech_to_text(audio_bytes):
    """Convert speech audio to text using Google Speech Recognition"""
    recognizer = sr.Recognizer()

    try:
        # Check if ffmpeg is available
        ffmpeg_available = _check_ffmpeg_installed()
        
        # Step 1: Convert WebM to WAV
        wav_path = tempfile.mktemp(suffix=".wav")
        
        if ffmpeg_available:
            # Method 1: Use ffmpeg via pydub (faster, if available)
            try:
                audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format="webm")
                audio.export(wav_path, format="wav")
            except Exception as e:
                return f"❌ Audio conversion failed: {str(e)}\n\n**Fix:** Install FFmpeg:\n- Scoop: `scoop install ffmpeg`\n- Or download: https://ffmpeg.org/download.html"
        else:
            # Method 2: Use ffmpeg command-line directly
            try:
                webm_path = tempfile.mktemp(suffix=".webm")
                with open(webm_path, "wb") as f:
                    f.write(audio_bytes)
                
                # Call ffmpeg directly
                result = subprocess.run(
                    ["ffmpeg", "-i", webm_path, "-acodec", "pcm_s16le", "-ar", "16000", wav_path],
                    capture_output=True,
                    timeout=10
                )
                
                if result.returncode != 0:
                    os.remove(webm_path)
                    return f"❌ FFmpeg not found or failed\n\n**Solution:** Install FFmpeg:\n- Scoop: `scoop install ffmpeg`\n- Choco (as Admin): `choco install ffmpeg -y`\n- Manual: https://ffmpeg.org/download.html"
                
                os.remove(webm_path)
            except FileNotFoundError:
                return f"❌ FFmpeg not installed\n\n**Install FFmpeg:**\n1. Scoop (recommended): `scoop install ffmpeg`\n2. Or download manually: https://ffmpeg.org/download.html"
            except Exception as e:
                return f"❌ Audio conversion failed: {str(e)}"

        # Step 2: Read wav file for speech recognition
        try:
            with sr.AudioFile(wav_path) as source:
                audio_data = recognizer.record(source)
        except Exception as e:
            return f"❌ Audio file read failed: {str(e)}"

        # Step 3: Perform speech recognition
        try:
            result = recognizer.recognize_google(audio_data)
        except sr.UnknownValueError:
            return "❌ Could not understand speech - please speak clearly and try again"
        except sr.RequestError as e:
            return f"❌ Google Speech Recognition unavailable: Check internet connection"
        except Exception as e:
            return f"❌ Speech recognition failed: {str(e)}"
        
        # Step 4: Clean up temp files
        try:
            os.remove(wav_path)
        except:
            pass
        
        return result
        
    except Exception as e:
        return f"❌ Unexpected error: {str(e)}"


async def generate_tts(text, voice):
    """Generate text-to-speech audio using Edge TTS"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
        file_path = fp.name

    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(file_path)

    return file_path


def get_voice_for_language(language):
    """Get the appropriate voice for the selected language"""
    voices = {
        "English": "en-IN-NeerjaNeural",
        "Hindi": "hi-IN-SwaraNeural",
        "Telugu": "te-IN-MohanNeural"
    }
    return voices.get(language, "en-IN-NeerjaNeural")
