"""NotebookLM-style study tools: summary, key points, quiz, flashcards.

Source ke chunks padh kar Qwen2.5 (Ollama) se summary/quiz banta hai.
Model na mile to extractive fallback chalta hai - source ke sabse
important hisse chun kar diye jate hain, taaki feature kabhi band na ho.
"""

import json
import re

from .config import LANGUAGES

try:
    import ollama
except ImportError:
    ollama = None


def _sample_chunks(df, max_chunks=36):
    """Poore source se barabar doori par chunks chuno, taaki summary
    sirf shuru ka hissa na ho, poori video/document cover ho."""
    if df is None or len(df) == 0:
        return []
    rows = [row for _, row in df.iterrows() if len(str(row["text"]).split()) >= 6]
    if len(rows) <= max_chunks:
        return rows
    step = len(rows) / max_chunks
    return [rows[int(i * step)] for i in range(max_chunks)]


def _context_text(df, max_chars=9000):
    parts = []
    total = 0
    for row in _sample_chunks(df):
        piece = " ".join(str(row["text"]).split())
        if total + len(piece) > max_chars:
            break
        parts.append(piece)
        total += len(piece)
    return "\n".join(parts)


def _ask_llm(prompt, models, model_name):
    if ollama is None or not model_name:
        return None
    if not any(name.startswith(model_name) for name in models):
        return None
    try:
        response = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response["message"]["content"].strip()
        return text or None
    except Exception:
        return None


def _fallback_points(df, count=8):
    """Model ke bina: source ke sabse lambe, alag-alag hisso se key lines."""
    rows = _sample_chunks(df, max_chunks=60)
    rows = sorted(rows, key=lambda r: len(str(r["text"])), reverse=True)
    points, seen = [], set()
    for row in rows:
        text = " ".join(str(row["text"]).split())
        first_sentence = re.split(r"(?<=[.!?])\s+", text)[0].strip()
        key = first_sentence.lower()[:60]
        if len(first_sentence.split()) < 6 or key in seen:
            continue
        seen.add(key)
        points.append(first_sentence[:220])
        if len(points) >= count:
            break
    return points


def summarize_source(df, title, language, style, models, model_name):
    """Source ki summary banao. Style: Short Summary / Detailed Notes / Key Points."""
    language_rule = LANGUAGES.get(language, LANGUAGES["English"])["instruction"]
    context = _context_text(df)

    if style == "Key Points":
        task = "Give 8 to 10 key points as bullet points. Each point one short line."
    elif style == "Detailed Notes":
        task = (
            "Make detailed study notes with small headings and bullet points "
            "under each heading, like exam revision notes."
        )
    else:
        task = "Write a short summary in 8 to 12 lines, then 5 key points as bullets."

    prompt = f"""You are a teaching assistant. Below is the transcript/content of a lecture titled "{title}".
{task}
Use ONLY the given content. Do not add outside information.
{language_rule}

Content:
{context}"""

    answer = _ask_llm(prompt, models, model_name)
    if answer:
        return answer

    points = _fallback_points(df)
    if not points:
        return "Is source mein summary banane layak content nahi mila."
    heading = f"**{title} — Key Points** (model offline hai, isliye source ke main hisse diye hain)\n\n"
    return heading + "\n".join(f"- {point}" for point in points)


def generate_quiz(df, title, language, models, model_name, question_count=5):
    """Source se MCQ quiz banao. Returns list of dicts ya khaali list."""
    language_rule = LANGUAGES.get(language, LANGUAGES["English"])["instruction"]
    context = _context_text(df, max_chars=7000)
    prompt = f"""From this lecture content titled "{title}", make {question_count} multiple choice questions for students.
Use ONLY the given content. {language_rule}
Reply with ONLY valid JSON, no extra text, in this exact format:
[{{"question": "...", "options": ["A", "B", "C", "D"], "answer_index": 0, "explanation": "one short line"}}]

Content:
{context}"""

    answer = _ask_llm(prompt, models, model_name)
    if not answer:
        return []
    try:
        start = answer.index("[")
        end = answer.rindex("]") + 1
        quiz = json.loads(answer[start:end])
        cleaned = []
        for item in quiz:
            options = item.get("options") or []
            if item.get("question") and len(options) >= 2:
                cleaned.append(
                    {
                        "question": str(item["question"]),
                        "options": [str(o) for o in options[:4]],
                        "answer_index": int(item.get("answer_index", 0)),
                        "explanation": str(item.get("explanation", "")),
                    }
                )
        return cleaned
    except Exception:
        return []


def generate_flashcards(df, title, language, models, model_name, card_count=6):
    """Source se revision flashcards (question-answer) banao."""
    language_rule = LANGUAGES.get(language, LANGUAGES["English"])["instruction"]
    context = _context_text(df, max_chars=7000)
    prompt = f"""From this lecture content titled "{title}", make {card_count} revision flashcards.
Front side: one short question. Back side: answer in 1-2 lines.
Use ONLY the given content. {language_rule}
Reply with ONLY valid JSON, no extra text, in this exact format:
[{{"front": "question", "back": "answer"}}]

Content:
{context}"""

    answer = _ask_llm(prompt, models, model_name)
    if answer:
        try:
            start = answer.index("[")
            end = answer.rindex("]") + 1
            cards = json.loads(answer[start:end])
            cleaned = [
                {"front": str(c["front"]), "back": str(c["back"])}
                for c in cards
                if c.get("front") and c.get("back")
            ]
            if cleaned:
                return cleaned
        except Exception:
            pass

    # Fallback: key points ko hi revision cards bana do
    return [
        {"front": f"Revision point {i}", "back": point}
        for i, point in enumerate(_fallback_points(df, count=card_count), start=1)
    ]
