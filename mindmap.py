"""Mind Map feature: topic se subtopic wala left-to-right map.

CSS/HTML/JavaScript par concept-based map banta hai (branches asli
subtopics hote hain), baaki topics par LLM, aur aakhir mein
video-group fallback.
"""

import html
import json
import re

import streamlit as st

from config import ANSWER_MODEL
from ui_components import render_html
from utils import format_timestamp

try:
    import ollama
except ImportError:
    ollama = None


# Concept-based mind map: branches asli subtopics hote hain (Box Model,
# Selectors...), video ke naam nahi. Har subtopic lecture chunks mein
# search hota hai - jo lecture mein nahi mila, wo map mein nahi aayega.
CONCEPT_MAP = {
    "css": {
        "Types of CSS": ["inline css", "internal css", "external css", "style tag"],
        "Selectors": ["element selector", "class selector", "id selector", "universal selector"],
        "Box Model": ["margin", "padding", "border", "content"],
        "Fonts, Text & Color": ["font-family", "font size", "text align", "color"],
        "Cascade & Specificity": ["cascade", "specificity", "important"],
        "Sizing & Units": ["width", "height", "vh", "vw", "rem", "em"],
        "Display": ["display block", "display inline", "inline-block", "display none"],
        "Position": ["position relative", "position absolute", "position fixed", "position sticky"],
        "Flexbox": ["flexbox", "justify-content", "align-items", "flex-direction"],
        "Grid": ["css grid", "grid-template", "grid gap"],
        "Responsive": ["media query", "breakpoint", "responsive"],
    },
    "html": {
        "Basic Structure": ["doctype", "html tag", "head tag", "body tag"],
        "Headings & Paragraphs": ["heading", "paragraph", "h1", "p tag"],
        "Links & Images": ["anchor tag", "href", "image tag", "img"],
        "Lists & Tables": ["unordered list", "ordered list", "table", "row span"],
        "Forms & Inputs": ["form", "input tag", "label", "placeholder"],
        "Semantic Tags": ["semantic", "header", "footer", "nav", "article"],
        "Entities & Code Tag": ["entities", "code tag", "pre tag", "quotation"],
        "Audio & Video": ["audio tag", "video tag", "iframe", "media"],
    },
    "javascript": {
        "Variables": ["variable", "let", "const", "var"],
        "Data Types": ["string", "number", "boolean", "null", "undefined"],
        "Operators": ["operator", "arithmetic", "comparison", "logical"],
        "Conditions": ["if else", "condition", "switch"],
        "Loops": ["for loop", "while loop", "do while"],
        "Functions": ["function", "return", "parameter", "argument"],
        "Arrays & Objects": ["array", "object", "push", "pop"],
        "DOM": ["dom", "document", "getelementbyid", "queryselector"],
    },
}
CONCEPT_MAP["js"] = CONCEPT_MAP["javascript"]


def _best_chunk_for_term(df, term):
    """Term ke liye sabse achha lecture chunk dhundho (title match ko zyada weight)."""
    term = term.lower()
    best_row, best_score = None, 0
    for _, row in df.iterrows():
        text = str(row["text"]).lower()
        title = str(row["title"]).lower()
        score = text.count(term) * 2 + (5 if term in title else 0)
        # Bahut chhote tukde (2-3 shabd) note ke kaam ke nahi hote
        if len(text.split()) >= 8:
            score += 1
        if score > best_score:
            best_row, best_score = row, score
    return best_row, best_score


def _note_from_chunk(text, term):
    """Chunk se wo hissa nikalo jahan term aaya hai, saaf short note ke roop mein."""
    clean = " ".join(str(text).split())
    idx = clean.lower().find(term.lower())
    if idx == -1:
        snippet = clean[:90]
    else:
        start = max(0, idx - 25)
        snippet = clean[start:start + 95]
        if start > 0 and " " in snippet:
            snippet = snippet.split(" ", 1)[1]  # aadha kata shabd hatao
    snippet = snippet.strip(" .")
    return snippet + ("..." if len(snippet) >= 90 else "")


def mindmap_concepts(topic, df):
    """CSS/HTML/JavaScript ke liye asli subtopic wala mind map."""
    concepts = CONCEPT_MAP.get(topic.strip().lower())
    if not concepts:
        return None

    branches = []
    for branch_name, terms in concepts.items():
        children = []
        for term in terms:
            row, score = _best_chunk_for_term(df, term)
            if row is None or score < 3:
                continue
            children.append(
                {
                    "name": (
                        term.title()
                        .replace("Css", "CSS")
                        .replace("Html", "HTML")
                        .replace("Id ", "ID ")
                        if len(term) > 3
                        else term.upper()
                    ),
                    "note": _note_from_chunk(row["text"], term),
                    "video": str(row["number"]),
                    "timestamp": format_timestamp(row["start"]),
                }
            )
            if len(children) >= 4:
                break
        # Branch tabhi dikhao jab uske kam se kam 2 subtopic lecture mein mile hon
        if len(children) >= 2:
            branches.append({"name": branch_name, "children": children})
        if len(branches) >= 6:
            break

    if not branches:
        return None
    return {"topic": topic.strip().upper(), "branches": branches}


def mindmap_fallback(topic, results):
    """LLM na mile to retrieved chunks ko video ke hisaab se group karo."""
    branches = []
    for (number, title), group in results.groupby(["number", "title"], sort=False):
        children = []
        for _, row in group.head(3).iterrows():
            words = str(row["text"]).strip().split()
            note = " ".join(words[:7]) + ("..." if len(words) > 7 else "")
            children.append(
                {
                    "name": f"{row['start_fmt']}",
                    "note": note,
                    "video": str(number),
                    "timestamp": str(row["start_fmt"]),
                }
            )
        branches.append({"name": f"Video #{number} - {title}", "children": children})
        if len(branches) >= 5:
            break
    return {"topic": topic, "branches": branches}


def mindmap_with_llm(topic, results, models, model_name=None):
    model_name = model_name or ANSWER_MODEL
    if ollama is None or not any(name.startswith(model_name) for name in models):
        return None
    records = results[["title", "number", "start_fmt", "text"]].copy()
    records["text"] = records["text"].astype(str).str.slice(0, 220)
    prompt = f"""From these lecture chunks about "{topic}", make a mind map.
Use ONLY topics actually present in the chunks. Maximum 5 branches, maximum 4 children per branch.
Reply with ONLY valid JSON in this exact shape, no extra text:
{{"topic": "{topic}", "branches": [{{"name": "branch name", "children": [{{"name": "subtopic", "note": "2 to 5 word note", "video": "video number", "timestamp": "start_fmt"}}]}}]}}

Chunks:
{records.to_json(orient="records")}
"""
    try:
        client = ollama.Client(host="http://127.0.0.1:11434")
        response = client.generate(model=model_name, prompt=prompt, stream=False)
        text = response["response"] if isinstance(response, dict) else response.response
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        data = json.loads(match.group(0))
        if data.get("branches"):
            data["topic"] = topic
            return data
    except Exception:
        return None
    return None


def render_mindmap(data):
    branch_html = []
    for branch in data.get("branches", [])[:5]:
        children_html = []
        for child in branch.get("children", [])[:4]:
            source = ""
            if child.get("video"):
                source = (
                    f' <span style="color:#16a34a;font-size:0.78rem;">'
                    f'Video #{html.escape(str(child["video"]))} · '
                    f'{html.escape(str(child.get("timestamp", "")))}</span>'
                )
            children_html.append(
                f'<div><b>{html.escape(str(child.get("name", "")))}</b> '
                f'<span style="color:#94a3b8;">— {html.escape(str(child.get("note", "")))}</span>'
                f"{source}</div>"
            )
        branch_html.append(
            f"""
            <div style="display:flex;align-items:center;">
              <div style="flex:0 0 22px;border-top:2px solid #94a3b8;"></div>
              <div style="flex:0 0 150px;font-weight:700;">{html.escape(str(branch.get("name", "")))}</div>
              <div style="flex:0 0 22px;border-top:2px solid #94a3b8;"></div>
              <div style="border-left:2px solid #94a3b8;padding-left:14px;
                          display:flex;flex-direction:column;gap:6px;font-size:0.92rem;">
                {''.join(children_html)}
              </div>
            </div>
            """
        )

    render_html(
        f"""
        <div style="overflow-x:auto;padding:20px 12px;border:1px solid #e5e7eb;
                    border-radius:14px;background:#f8fafc;color:#111827;">
          <div style="display:flex;align-items:center;min-width:680px;">
            <div style="flex:0 0 auto;border:2px solid #6366f1;border-radius:999px;
                        padding:8px 28px;font-weight:800;background:#ffffff;">
              {html.escape(str(data.get("topic", "")))}
            </div>
            <div style="flex:0 0 34px;border-top:2px solid #94a3b8;"></div>
            <div style="flex:1;border-left:2px solid #94a3b8;
                        display:flex;flex-direction:column;gap:20px;padding:6px 0;">
              {''.join(branch_html)}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
