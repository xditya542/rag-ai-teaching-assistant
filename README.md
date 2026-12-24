# RAG-Based AI Teaching Assistant

A local AI assistant that answers student questions **only from recorded lecture videos** — with the video name and timestamp as proof, so students can jump to the exact moment in the lecture.

Unlike general chatbots, it does not guess from the internet. If the answer is not in the lecture, it says so. Everything runs on your own computer, so college data stays private and no internet is needed for answering.

## How It Works

```text
Lecture Video
   -> Audio (MP3)
   -> Whisper transcription with timestamps (JSON)
   -> Text chunks
   -> BGE-M3 embeddings (stored in embeddings.joblib)
   -> Student asks a question
   -> Most matching lecture chunks are retrieved (cosine similarity)
   -> Qwen2.5 (via Ollama) generates the answer from those chunks
   -> Answer + video name + timestamp
```

## Tech Stack

- **Python**
- **Whisper** — speech-to-text transcription of lectures
- **BGE-M3** — embeddings for semantic search
- **Qwen2.5 via Ollama** — local LLM for answer generation
- **Pandas, NumPy, scikit-learn, Joblib** — data handling and similarity search

## Project Files

| File | Purpose |
| --- | --- |
| `01_mp3_to_json.py` | Converts lecture audio (MP3) into timestamped transcript JSON |
| `02_preprocess_json.py` | Creates embeddings from transcript chunks and saves `embeddings.joblib` |
| `03_process_incoming.py` | Takes a student question and generates the answer with source |
| `04_merge_chunks.py` | Merges small transcript chunks |
| `renaming_files.py` | Helper to rename lecture files in order |

## How to Run

1. Install [Ollama](https://ollama.com) and pull the models:

   ```powershell
   ollama pull bge-m3
   ollama pull qwen2.5:3b
   ```

   > `qwen2.5:3b` is recommended for 8 GB RAM laptops. On a machine with 16 GB+ RAM, `qwen2.5:7b` gives better answers — just change the model name in `03_process_incoming.py`.

2. Install the Python libraries:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Put your lecture MP3 files in the `audios/` folder, then run the pipeline:

   ```powershell
   python 01_mp3_to_json.py
   python 02_preprocess_json.py
   ```

4. Ask questions:

   ```powershell
   python 03_process_incoming.py
   ```

   Type a question related to the lecture when `Ask a Question:` appears.

## Note

Lecture audio, transcripts and `embeddings.joblib` are not included in this repository. Add your own lectures in `audios/` and run steps 3–4 above to generate them.

## Team

BE (AI & ML) project at ISBM College of Engineering, Pune.

- Aditya Kumar
- Devraj Sarkar
- Om Kottalwar
- Sahil Shambharkar

Guide: Prof. Hrusikesh Ingole
