"""RAG ka asal engine: knowledge base load, search, prompt aur answer.

Retrieval BGE-M3 embeddings se hota hai jab Ollama chal raha ho - course
lectures ke liye bhi aur added PDF/DOCX/YouTube source ke liye bhi.
Ollama na mile to TF-IDF fallback use hota hai.

Answer hamesha LLM (Qwen2.5) apne shabdon mein banata hai. Model offline
ho to chunk ki line copy-paste NAHI hoti; app saaf bolta hai ki proper
answer ke liye Ollama model chahiye.
"""

import glob
import os

import joblib
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import ANSWER_MODEL, EMBED_MODEL, LANGUAGES
from .utils import format_timestamp

try:
    import ollama
except ImportError:
    ollama = None


@st.cache_data(show_spinner=False)
def load_knowledge_base(path, modified_time):
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def build_tfidf(texts):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


@st.cache_data(ttl=30, show_spinner=False)
def ollama_models():
    """Ollama chal raha hai to model names ki list, warna khaali list."""
    if ollama is None:
        return []
    try:
        client = ollama.Client(host="http://127.0.0.1:11434")
        result = client.list()
        models = result.get("models", []) if isinstance(result, dict) else result.models
        names = []
        for model in models:
            name = model.get("model") or model.get("name") if isinstance(model, dict) else (
                getattr(model, "model", None) or getattr(model, "name", None)
            )
            if name:
                names.append(name)
        return names
    except Exception:
        return []


def find_knowledge_bases():
    options = {}
    for path in ["merged_embeddings.joblib", "embeddings.joblib"]:
        if os.path.exists(path):
            label = "Merged Chunks" if "merged" in path else "Original Chunks"
            options[f"{label} ({path})"] = path
    return options


@st.cache_data(show_spinner=False)
def _embed_texts(texts):
    """Added source (PDF/DOCX/YouTube) ke chunks ke BGE-M3 embeddings.

    Ek baar ban kar cache ho jate hain, isliye har question par dobara
    embedding nahi banti.
    """
    client = ollama.Client(host="http://127.0.0.1:11434")
    embeddings = []
    for i in range(0, len(texts), 32):
        batch = list(texts[i:i + 32])
        result = client.embed(model=EMBED_MODEL, input=batch)
        embeddings.extend(result.embeddings)
    return embeddings


def _embedding_matrix(df):
    """Har row ke liye 1024-dim embedding lao.

    Course chunks ke paas pehle se BGE-M3 embedding hai. Added source ke
    chunks ke paas dummy embedding hoti hai, unki asli embedding yahan
    ban jati hai - isliye PDF/DOCX/YouTube par bhi meaning-based search
    chalta hai, sirf keyword matching nahi.
    """
    stored = []
    missing_idx = []
    missing_texts = []
    for idx, row in df.reset_index(drop=True).iterrows():
        emb = row.get("embedding")
        if emb is not None and len(emb) == 1024 and any(float(v) != 0.0 for v in emb):
            stored.append([float(v) for v in emb])
        else:
            stored.append(None)
            missing_idx.append(idx)
            missing_texts.append(str(row["text"]))
    if missing_texts:
        fresh = _embed_texts(tuple(missing_texts))
        for idx, emb in zip(missing_idx, fresh):
            stored[idx] = [float(v) for v in emb]
    return np.array(stored, dtype=float)


def retrieve(df, query, top_k, models):
    """Top-K chunks nikalo. BGE-M3 mile to embedding search, warna TF-IDF."""
    df = df.reset_index(drop=True)
    use_ollama_embed = (
        ollama is not None
        and any(name.startswith(EMBED_MODEL) for name in models)
    )

    similarities = None
    mode = "TF-IDF Fallback"
    if use_ollama_embed:
        try:
            client = ollama.Client(host="http://127.0.0.1:11434")
            question_embedding = client.embed(
                model=EMBED_MODEL, input=[query]
            ).embeddings[0]
            matrix = _embedding_matrix(df)
            similarities = cosine_similarity(
                matrix, [question_embedding]
            ).flatten()
            mode = "BGE-M3 Embeddings"
        except Exception:
            similarities = None

    if similarities is None:
        vectorizer, matrix = build_tfidf(tuple(df["text"].astype(str)))
        question_vector = vectorizer.transform([query])
        similarities = cosine_similarity(matrix, question_vector).flatten()
        mode = "TF-IDF Fallback"

    top_k = max(1, min(int(top_k), len(df)))
    top_idx = similarities.argsort()[::-1][0:top_k]
    results = df.iloc[top_idx].copy()
    results["similarity"] = similarities[top_idx]
    results["start_fmt"] = results["start"].apply(format_timestamp)
    results["end_fmt"] = results["end"].apply(format_timestamp)
    return results, mode


def _language_dict(language):
    """App language ka naam bhejta hai ("Hinglish"), prompt ko uski details chahiye."""
    if isinstance(language, dict):
        return language
    return LANGUAGES.get(language, LANGUAGES["English"])


def _source_name(row):
    """Chunk ka source proof: document mein page/section, video mein timestamp."""
    label = str(row.get("source_label") or "").strip()
    title = str(row.get("title") or "Source").strip()
    if label:
        return f"{title}, {label}"
    number = str(row.get("number") or "").strip()
    start = str(row.get("start_fmt") or "").strip()
    if number and not number.startswith("YT-") and number != "DOC":
        return f"Video #{number} - {title}, at {start}"
    return f"{title}, at {start}"


def build_prompt(question, results, language, history):
    language = _language_dict(language)
    if history:
        previous = (
            f"Previous question: {history[-1]['question']}\n"
            f"Previous answer: {history[-1]['answer']}"
        )
    else:
        previous = "No previous question."

    evidence = []
    for i, (_, row) in enumerate(results.iterrows(), start=1):
        evidence.append(
            f"[{i}] Source: {_source_name(row)}\n{str(row['text']).strip()}"
        )
    evidence_text = "\n\n".join(evidence)

    return f"""You are a helpful teaching assistant. A student added a source
(course lecture, YouTube video, PDF or DOCX document) and is asking a
question about it. Below are the most relevant parts retrieved from
that source.

EVIDENCE:
{evidence_text}
---------------------------------
Previous conversation (only to understand follow-up questions):
{previous}
---------------------------------
Student's question: "{question}"

Write a proper, complete answer to the question:
- Use ONLY the information in the evidence above. Do not use outside knowledge.
- Explain in your OWN words like a teacher. Do NOT copy-paste lines or
  sentences from the evidence. Combine information from all relevant
  evidence parts into one clear answer.
- Start with the direct answer in 1-2 lines.
- Then explain it properly: meaning, how it works, and why it matters.
  Use short bullet points or steps when the topic has parts or a process.
  Give an example only if the evidence contains one.
- If the question asks "what is X", give the definition first, then the
  explanation. If it asks "how", give the steps in order. If it asks
  "why", give the reason from the evidence.
- {language['instruction']}
- Do not repeat the question. Do not mention chunks, evidence numbers
  in the explanation, or your reasoning.
- End with one line starting with "Source:" naming the source(s) you
  used, with page/section number for documents or timestamp for videos.
- If the evidence does not contain the answer, reply only with:
  "{language['unrelated']}"
"""


def generate_answer(prompt, results, language, models, model_name=None):
    """LLM se proper answer banao. Model na mile to chunk copy NAHI hota."""
    model_name = model_name or ANSWER_MODEL
    language = _language_dict(language)
    if ollama is not None and any(name.startswith(model_name) for name in models):
        last_error = None
        for _ in range(2):
            try:
                client = ollama.Client(host="http://127.0.0.1:11434")
                response = client.generate(
                    model=model_name,
                    prompt=prompt,
                    stream=False,
                    options={
                        "temperature": 0.2,
                        "num_ctx": 8192,
                        "num_predict": 600,
                        "repeat_penalty": 1.1,
                    },
                )
                text = response["response"] if isinstance(response, dict) else response.response
                if text and text.strip():
                    return text.strip(), True
            except Exception as error:  # model load fail ho to ek baar aur try
                last_error = error
        _ = last_error

    # Model offline: keyword wali line paste karne ke bajaye saaf batao.
    top = results.iloc[0]
    return (
        "Proper answer banane ke liye Ollama ka answer model "
        f"({model_name}) chal raha hona chahiye, wo abhi nahi mila.\n"
        "Terminal mein Ollama start karo aur sidebar mein sahi model "
        "select karke phir question pucho.\n"
        f"Source: {_source_name(top)}"
    ), False


def find_audio(number):
    matches = sorted(glob.glob(os.path.join("audios", f"{number}_*.mp3")))
    return matches[0] if matches else None
