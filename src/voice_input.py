"""Voice question feature: bol kar question pucho.

Future scope wala feature - student mic se bolega, Whisper usko text
mein badlega, phir wahi text RAG pipeline mein question ban jayega.
"""

import os
import tempfile

_whisper_model = None


def transcribe_audio(audio_bytes, suffix=".wav"):
    """Recorded audio ko text mein badlo. Returns (text, error)."""
    global _whisper_model
    try:
        import whisper
    except ImportError:
        return "", (
            "openai-whisper install nahi hai. Terminal mein chalao: "
            "python -m pip install openai-whisper"
        )

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name

        if _whisper_model is None:
            # 'base' model chhota hai, 8 GB RAM par aaram se chalta hai
            _whisper_model = whisper.load_model("base")
        result = _whisper_model.transcribe(temp_path, fp16=False)
        text = (result.get("text") or "").strip()
        if not text:
            return "", "Audio mein kuch samajh nahi aaya, dobara bol kar try karo."
        return text, ""
    except Exception as error:
        return "", f"Voice samajhne mein dikkat aayi: {error}"
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
