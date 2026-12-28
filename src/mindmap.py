"""Mind Map feature: topic se subtopic wala left-to-right map.

CSS/HTML/JavaScript par concept-based map banta hai (branches asli
subtopics hote hain), baaki topics par LLM, aur aakhir mein
video-group fallback.
"""

import html
import json
import re

import streamlit as st

from .config import ANSWER_MODEL
from .ui_components import render_html
from .utils import format_timestamp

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

# Clean one-line notes. A subtopic is shown only when it is found in the
# lecture chunks, but the note itself is a proper short explanation --
# never a raw transcript fragment like "so here I gave margin...".
CLEAN_NOTES = {
    # CSS
    "inline css": "style written inside a single HTML tag",
    "internal css": "style written in a style tag in the same page",
    "external css": "style written in a separate .css file",
    "style tag": "tag used to write CSS inside the HTML page",
    "element selector": "selects all elements of one tag type",
    "class selector": "selects elements by class name, starts with a dot",
    "id selector": "selects one element by id, starts with #",
    "universal selector": "selects every element on the page",
    "margin": "space outside the border of an element",
    "padding": "space inside the border, around the content",
    "border": "line around the padding and content",
    "content": "the actual text or image inside the box",
    "font-family": "sets which font the text uses",
    "font size": "sets how big the text appears",
    "text align": "aligns text left, center or right",
    "color": "sets the text or background colour",
    "cascade": "later and stronger rules override earlier ones",
    "specificity": "decides which rule wins when rules conflict",
    "important": "forces a rule to win over others",
    "width": "sets the horizontal size of an element",
    "height": "sets the vertical size of an element",
    "vh": "unit based on screen height",
    "vw": "unit based on screen width",
    "rem": "unit based on the root font size",
    "em": "unit based on the parent font size",
    "display block": "takes the full width, starts on a new line",
    "display inline": "takes only needed width, stays in the line",
    "inline-block": "stays in line but accepts width and height",
    "display none": "hides the element completely",
    "position relative": "moves element from its normal place",
    "position absolute": "places element relative to its parent",
    "position fixed": "stays fixed on screen while scrolling",
    "position sticky": "sticks after scrolling to a point",
    "flexbox": "one-direction layout for rows or columns",
    "justify-content": "aligns flex items along the main axis",
    "align-items": "aligns flex items across the main axis",
    "flex-direction": "sets row or column direction in flexbox",
    "css grid": "two-direction layout with rows and columns",
    "grid-template": "defines grid rows and columns",
    "grid gap": "space between grid rows and columns",
    "media query": "applies styles for a screen size",
    "breakpoint": "screen width where layout changes",
    "responsive": "layout adjusts to mobile and desktop",
    # HTML
    "doctype": "tells the browser this is an HTML5 page",
    "html tag": "root tag that wraps the whole page",
    "head tag": "holds page information, not visible content",
    "body tag": "holds all visible page content",
    "heading": "titles from h1 biggest to h6 smallest",
    "paragraph": "block of normal text",
    "h1": "the biggest heading tag",
    "p tag": "tag used for a paragraph",
    "anchor tag": "creates a clickable link",
    "href": "attribute that holds the link address",
    "image tag": "shows an image on the page",
    "img": "tag used to add an image",
    "unordered list": "bullet list without numbers",
    "ordered list": "numbered list",
    "table": "shows data in rows and columns",
    "row span": "merges table cells across rows",
    "form": "collects user input and submits it",
    "input tag": "field where user types data",
    "label": "name shown for an input field",
    "placeholder": "hint text inside an empty input",
    "semantic": "tags that describe their meaning",
    "header": "top section of a page",
    "footer": "bottom section of a page",
    "nav": "section with navigation links",
    "article": "self-contained piece of content",
    "entities": "special codes for symbols like < and >",
    "code tag": "shows computer code text",
    "pre tag": "shows text exactly as written",
    "quotation": "tags for quoted text",
    "audio tag": "plays audio on the page",
    "video tag": "plays video on the page",
    "iframe": "embeds another page inside this page",
    "media": "audio, video and image content",
    # JavaScript
    "variable": "named box that stores a value",
    "let": "declares a variable that can change",
    "const": "declares a value that cannot change",
    "var": "old way to declare a variable",
    "string": "text value in quotes",
    "number": "numeric value",
    "boolean": "true or false value",
    "null": "intentionally empty value",
    "undefined": "variable declared but no value given",
    "operator": "symbol that performs an operation",
    "arithmetic": "plus, minus, multiply, divide operations",
    "comparison": "compares two values, gives true or false",
    "logical": "AND, OR, NOT operations",
    "if else": "runs code based on a condition",
    "condition": "test that is true or false",
    "switch": "chooses one case from many values",
    "for loop": "repeats code a fixed number of times",
    "while loop": "repeats code while condition is true",
    "do while": "runs once, then repeats while true",
    "function": "reusable block of code",
    "return": "sends a value back from a function",
    "parameter": "input a function receives",
    "argument": "actual value passed to a function",
    "array": "list of values in one variable",
    "object": "collection of key-value pairs",
    "push": "adds an item at the end of an array",
    "pop": "removes the last item of an array",
    "dom": "page structure JavaScript can change",
    "document": "object representing the whole page",
    "getelementbyid": "finds an element by its id",
    "queryselector": "finds an element using a CSS selector",
}


def _best_chunk_for_term(df, term):
    """Term ke liye sabse achha lecture chunk dhundho (title match ko zyada weight)."""
    term = term.lower()
    best_row, best_score = None, 0
    for _, row in df.iterrows():
        text = str(row["text"]).lower()
        title = str(row["title"]).lower()
        hits = len(re.findall(r"\b" + re.escape(term) + r"\b", text))
        title_hit = bool(re.search(r"\b" + re.escape(term) + r"\b", title))
        score = hits * 2 + (5 if title_hit else 0)
        # Bahut chhote tukde (2-3 shabd) note ke kaam ke nahi hote
        if len(text.split()) >= 8:
            score += 1
        if score > best_score:
            best_row, best_score = row, score
    return best_row, best_score


def _note_from_chunk(text, term):
    """Clean short note for a subtopic.

    Known concepts get a proper one-line explanation. Unknown terms get
    no note instead of a raw transcript fragment.
    """
    return CLEAN_NOTES.get(term.strip().lower(), "")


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
            note = "covered in this part of the lecture"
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
{{"topic": "{topic}", "branches": [{{"name": "branch name", "children": [{{"name": "subtopic", "note": "clean 6 to 12 word explanation in your own words, never copy transcript phrases like I will or so here", "video": "video number", "timestamp": "start_fmt"}}]}}]}}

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
            note = str(child.get("note", "")).strip()
            note_html = (
                f' <span style="color:#64748b;">— {html.escape(note)}</span>'
                if note
                else ""
            )
            children_html.append(
                f'<div><b>{html.escape(str(child.get("name", "")))}</b>'
                f"{note_html}{source}</div>"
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
