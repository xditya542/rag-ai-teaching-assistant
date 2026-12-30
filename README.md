# RAG-Based AI Teaching Assistant

**Intelligent Course Content Retrieval and Question Answering**

Final Year BE Project — ISBM College of Engineering, Pune  
Department of Artificial Intelligence and Machine Learning

**Presented by:** Sahil Shambharkar, Devraj Sarkar, Aditya Kumar, Om Kottalwar  
**Guided by:** Prof. Hrushikesh Ingole

---

## Problem

Students watch long lecture videos again and again to find one small topic.
Normal search matches words, it does not understand the question, and the
student does not know from where the answer has come.

## Solution

The student asks a question and the system answers **only from the lecture
or added source**, with the video name and timestamp (or document page
number) as proof. The system runs locally with Ollama, so college data
remains private.

Like NotebookLM, a student can also add any YouTube lecture link or
PDF/DOCX/PPT notes, get a summary, and then ask questions from that source.

## Features

- Question answering from recorded course lectures with timestamp proof
- Add any YouTube lecture by link — summary + questions from that video,
  with a clickable link that opens YouTube at the exact timestamp
- Add PDF, DOCX, PPT and TXT files — answers show the page or slide number
- Proper answers in the system's own words, not copied lines from the source
- Summary, detailed study notes and key points for any source
- MCQ quiz and revision flashcards generated from the source
- Topic mind map with real subtopics, clean notes, video and timestamp proof
- Answers in English, Hindi, Hinglish and Marathi
- Voice question using Whisper
- Chat history with follow-up questions
- College Library — subject-wise lectures and notes at one place
- Model selection — any Ollama chat model (default Qwen2.5 3B for 8 GB RAM,
  Qwen2.5 7B or better on bigger machines)
- RAG prompt inspector so a teacher can verify the retrieved evidence

## How It Works

```text
Lecture Video / YouTube Link / PDF / DOCX / PPT
        |
Whisper transcription / captions / document text
        |
Chunks with timestamp or page number
        |
BGE-M3 embeddings (Ollama) stored with Joblib
        |
Student question -> similarity search -> top-k chunks
        |
Qwen2.5 answer + source proof (video + time / page)
```

If Ollama is offline, the app still works with TF-IDF search and
extractive answers, so the demo never fully stops.

## Project Structure

```text
rag-ai-teaching-assistant/
|-- app.py                  Streamlit entry point (run this file)
|-- requirements.txt        Python libraries
|-- src/                    Application code
|   |-- config.py           Languages, models and subject settings
|   |-- models.py           Classes from the class diagram
|   |-- rag_engine.py       Knowledge base, retrieval and answer generation
|   |-- mindmap.py          Topic mind map feature
|   |-- youtube_lecture.py  Add a YouTube lecture by link
|   |-- document_loader.py  PDF / DOCX / PPT / TXT to chunks
|   |-- summarizer.py       Summary, quiz and flashcards
|   |-- voice_input.py      Ask a question by speaking
|   |-- library.py          Subject-wise college library
|   |-- ui_components.py    CSS design and HTML helpers
|   `-- utils.py            Small helper functions
|-- scripts/                Lecture preparation pipeline
|   |-- 01_mp3_to_json.py       Audio to timestamped transcript
|   |-- 02_preprocess_json.py   Transcript chunks to embeddings
|   |-- 03_process_incoming.py  Terminal question answering
|   |-- 04_merge_chunks.py      Merge small transcript chunks
|   `-- renaming_files.py       Rename lecture files in order
`-- docs/                   Project notes
```

Lecture audio, transcripts and `embeddings.joblib` are kept locally and
are not committed to GitHub because of their size.

## How to Run

1. Install [Ollama](https://ollama.com) and pull the models:

   ```powershell
   ollama pull qwen2.5:3b
   ollama pull bge-m3
   ```

   On a 16 GB RAM machine, `qwen2.5:7b` gives better answers and can be
   selected from the app sidebar.

2. Install Python libraries:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Run the web app:

   ```powershell
   python -m streamlit run app.py
   ```

4. In the app, use the **Add Source** tab to add a YouTube lecture link
   or PDF/DOCX/PPT notes, read its summary, then ask questions in the
   **Ask Assistant** tab.

## Building the Course Knowledge Base

Lecture audio files and embeddings are not included in this repository
because of their size. To build them locally:

1. Keep lecture MP3 files in the `audios/` folder.
2. Run `python scripts/01_mp3_to_json.py` to create transcripts in `jsons/`.
3. Run `python scripts/04_merge_chunks.py` to merge small chunks into `new_jsons/`.
4. Run `python scripts/02_preprocess_json.py` to create `embeddings.joblib`.
5. Keep `embeddings.joblib` in the project root, beside `app.py`.
6. Run the app — the course lectures will appear automatically.

## Tech Stack

| Part | Technology |
| --- | --- |
| Language | Python |
| Speech to text | Whisper |
| Embeddings | BGE-M3 (Ollama) |
| Answer generation | Qwen2.5 (Ollama, runs locally) |
| Storage | Joblib |
| Web UI | Streamlit |

## Hardware

- Laptop with Core i5 or Ryzen 5 processor
- 8 GB RAM minimum (Qwen2.5 3B), 16 GB recommended (Qwen2.5 7B)
- 20 GB free storage
- GPU optional

## Future Scope

- Support for more lecture languages
- Automatic chapter detection in long lectures
- Student progress tracking and weak-topic detection
- Deployment on a college server for all students
