"""RAG ka asal engine: knowledge base load, search, prompt aur answer.

Retrieval BGE-M3 embeddings se hota hai jab Ollama chal raha ho,
warna TF-IDF fallback use hota hai taaki app kabhi band na ho.
"""

import glob
import os

import joblib
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import ANSWER_MODEL, EMBED_MODEL, LANGUAGES
from utils import format_timestamp

try:
    import ollama
except ImportError:
    ollama = None


@st.cache_data(show_spinner=False)
def load_knowledge_base(path, modified_time):
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def build_tfidf(texts):
    vectorizer = TfidfVectorizer(stop_words="english")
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


def retrieve(df, query, top_k, models):
    """Top-K chunks nikalo. BGE-M3 mile to embedding search, warna TF-IDF."""
    embedding_dim = len(df["embedding"].iloc[0]) if "embedding" in df.columns else 0
    has_youtube_chunks = (
        "youtube_url" in df.columns and df["youtube_url"].fillna("").astype(bool).any()
    )
    use_ollama_embed = (
        ollama is not None
        and embedding_dim == 1024  # BGE-M3 ki dimension
        and any(name.startswith(EMBED_MODEL) for name in models)
        and not has_youtube_chunks
    )

    if use_ollama_embed:
        try:
            client = ollama.Client(host="http://127.0.0.1:11434")
            question_embedding = client.embed(model=EMBED_MODEL, input=[query]).embeddings[0]
            similarities = cosine_similarity(
                np.vstack(df["embedding"]), [question_embedding]
            ).flatten()
            mode = "BGE-M3 Embeddings"
        except Exception:
            use_ollama_embed = False

    if not use_ollama_embed:
        vectorizer, matrix = build_tfidf(tuple(df["text"].astype(str)))
        question_vector = vectorizer.transform([query])
        similarities = cosine_similarity(matrix, question_vector).flatten()
        mode = "TF-IDF Fallback"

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


def build_prompt(question, results, language, history):
    language = _language_dict(language)
    if history:
        previous = (
            f"Previous question: {history[-1]['question']}\n"
            f"Previous answer: {history[-1]['answer']}"
        )
    else:
        previous = "No previous question."

    records = results[["title", "number", "start_fmt", "end_fmt", "text"]].to_json(
        orient="records"
    )
    return f"""I am teaching web development using Sigma web development course. Here are videos subtitle chunks containing video titles, video number, start time, end time, the text at that time:

{records}
---------------------------------
Previous conversation (only to understand follow-up questions):
{previous}
---------------------------------
user's question : "{question}"

Answer using ONLY the information in the chunks above. Do not use outside knowledge.
{language['instruction']}
First explain the answer in 3 to 5 short, simple lines.
If this is a follow-up question, connect your answer to the previous topic.
Do not explain your reasoning, do not list out the chunk data, do not repeat the question.
Give the final answer in this exact format:

<your short explanation>
Source: {language['format']}

If multiple videos are relevant, write the explanation once and then list each source on a new line in the same format.
If the question is unrelated to the course, or the chunks do not contain the answer, respond only with: "{language['unrelated']}"
"""


def generate_answer(prompt, results, language, models, model_name=None):
    model_name = model_name or ANSWER_MODEL
    language = _language_dict(language)
    """Ollama model mile to LLM answer, warna top chunk se seedha answer."""
    if ollama is not None and any(name.startswith(model_name) for name in models):
        try:
            client = ollama.Client(host="http://127.0.0.1:11434")
            response = client.generate(model=model_name, prompt=prompt, stream=False)
            text = response["response"] if isinstance(response, dict) else response.response
            return text.strip(), True
        except Exception:
            pass

    # Fallback: sabse achha chunk hi answer hai, source ke saath
    top = results.iloc[0]
    source = (
        language["format"]
        .replace("<video_number>", str(top["number"]))
        .replace("<video_title>", str(top["title"]))
        .replace("<start_fmt>", str(top["start_fmt"]))
    )
    explanation = str(top["text"]).strip()
    if len(explanation) > 350:
        explanation = explanation[:350].rsplit(" ", 1)[0] + "..."
    return f"{explanation}\nSource: {source}", False


def find_audio(number):
    matches = sorted(glob.glob(os.path.join("audios", f"{number}_*.mp3")))
    return matches[0] if matches else None
