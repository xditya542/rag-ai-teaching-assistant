"""
RAG-Based AI Teaching Assistant - Final Year Project (Streamlit App)

NotebookLM-style study assistant jo sirf diye gaye lecture/source se
answer deta hai, source proof (video timestamp / page number) ke saath.

Features:
    - Course lectures se question-answer (Whisper + BGE-M3 + Qwen2.5, Ollama)
    - Koi bhi YouTube lecture link add karo -> summary + usi se question
    - PDF / DOCX notes, PPT / TXT add karo
    - Summary, Detailed Notes, Key Points, Quiz, Flashcards
    - Topic Mind Map
    - Hindi / Hinglish / Marathi / English answers
    - Voice se question (Whisper)
    - College Library: subject-wise saare sources ek jagah
    - Chat history aur follow-up questions

File structure:
    config.py            languages, models, subjects settings
    models.py            PPT class diagram wali classes
    rag_engine.py        search, prompt, answer generation
    mindmap.py           mind map feature
    youtube_lecture.py   YouTube link se captions/chunks
    document_loader.py   PDF/DOCX/PPT/TXT se chunks
    summarizer.py        summary, quiz, flashcards
    voice_input.py       bol kar question
    library.py           subject-wise college library
    ui_components.py     design/CSS
    utils.py             chhote helpers
    01..04 pipeline      audio -> transcript -> embeddings

Run:
    python -m streamlit run app.py
"""

import glob
import html
import os

import pandas as pd
import streamlit as st

from config import (
    ANSWER_MODEL,
    DEFAULT_SUBJECTS,
    LANGUAGES,
    PRESET_QUESTIONS,
    SUMMARY_STYLES,
)
from document_loader import document_to_chunks
from library import list_subjects, load_source, load_subject, save_source
from mindmap import (
    mindmap_concepts,
    mindmap_fallback,
    mindmap_with_llm,
    render_mindmap,
)
from rag_engine import (
    build_prompt,
    find_audio,
    find_knowledge_bases,
    generate_answer,
    load_knowledge_base,
    ollama_models,
    retrieve,
)
from summarizer import generate_flashcards, generate_quiz, summarize_source
from ui_components import inject_styles, render_html
from utils import format_timestamp, is_follow_up
from voice_input import transcribe_audio
from youtube_lecture import (
    extract_youtube_id,
    fetch_youtube_title,
    fetch_youtube_transcript,
    save_custom_video,
    transcript_to_chunks,
)

st.set_page_config(
    page_title="RAG AI Teaching Assistant",
    page_icon="🎓",
    layout="wide",
)
inject_styles()

# ------------------------------------------------------------ session state
for key, value in {
    "history": [],
    "pending_question": "",
    "custom_df": None,
    "custom_title": "",
    "last_answer": None,
    "summary_output": "",
    "quiz_output": [],
    "flashcards_output": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = value


def normalize_df(frame):
    """Har source ke DataFrame mein ek jaise columns rakho."""
    if frame is None:
        return None
    frame = frame.copy()
    defaults = {
        "youtube_url": "",
        "source_type": "course",
        "source_label": "",
        "subject": "",
    }
    for column, default in defaults.items():
        if column not in frame.columns:
            frame[column] = default
        frame[column] = frame[column].fillna(default)
    return frame


def source_badge(row):
    """Answer card par source proof: video timestamp ya page/slide number."""
    label = str(row.get("source_label") or "")
    if label:
        return f"📄 {label}"
    return f"🎬 Video #{row['number']} &nbsp; ⏱️ {row['start_fmt']}"


# ------------------------------------------------------------------ sidebar
knowledge_bases = find_knowledge_bases()
models = ollama_models()

with st.sidebar:
    st.markdown("## ⚙️ Settings")

    base_df = None
    if knowledge_bases:
        kb_label = st.selectbox("Course Knowledge Base", list(knowledge_bases.keys()))
        kb_path = knowledge_bases[kb_label]
        base_df = normalize_df(
            load_knowledge_base(kb_path, os.path.getmtime(kb_path))
        )
    else:
        st.warning(
            "Course embeddings nahi mile. Pehle 02_preprocess_json.py chalao, "
            "ya Add Source tab se YouTube/PDF add karo."
        )

    # Better model choose karne ka option (jo Ollama mein install hai)
    chat_models = [
        name for name in models
        if any(tag in name for tag in ("qwen", "gemma", "llama", "mistral"))
    ]
    if chat_models:
        default_index = next(
            (i for i, name in enumerate(chat_models) if name.startswith(ANSWER_MODEL)),
            0,
        )
        selected_model = st.selectbox(
            "Answer Model (Ollama)", chat_models, index=default_index
        )
    else:
        selected_model = ANSWER_MODEL
        st.caption(
            f"⚠️ Ollama model nahi mila. Terminal mein chalao: "
            f"`ollama pull {ANSWER_MODEL}` — tab tak basic answer chalega."
        )

    language = st.selectbox(
        "Answer Language", list(LANGUAGES.keys()), index=2  # Hinglish default
    )
    top_k = st.slider("Top-K Chunks", 3, 10, 5)

    source_choice = "Course Lectures"
    if st.session_state.custom_df is not None:
        source_choice = st.radio(
            "Answer Source",
            ["Course Lectures", "Added Source", "Both"],
            index=1,
        )
        st.caption(f"Added: {st.session_state.custom_title}")

    if st.button("🧹 Clear Chat History"):
        st.session_state.history = []
        st.session_state.last_answer = None
        st.rerun()

    st.markdown("---")
    st.markdown("### 🩺 System Health")
    if models:
        st.markdown(
            '<span class="health-ok">● Ollama Online</span>',
            unsafe_allow_html=True,
        )
        st.caption("Models: " + ", ".join(models))
    else:
        st.markdown(
            '<span class="health-off">● Ollama Offline</span>',
            unsafe_allow_html=True,
        )
    if base_df is not None:
        embedding_dim = (
            len(base_df["embedding"].iloc[0])
            if "embedding" in base_df.columns and len(base_df)
            else 0
        )
        st.markdown(f"📦 Course Chunks: **{len(base_df)}**")
        st.markdown(f"📐 Vector Dimension: **{embedding_dim}**")
        st.markdown(
            f"🎧 Audio Files: **{len(glob.glob(os.path.join('audios', '*.mp3')))} MP3s**"
        )

    with st.expander("ℹ️ About This Project"):
        st.markdown(
            """
            **Pipeline:** Lecture → Whisper → Chunks → BGE-M3 Embeddings
            → Retrieval → Qwen2.5 Answer with Source

            Answer sirf diye gaye lecture/source se aata hai.
            Har answer ke saath video timestamp ya page number
            proof ke roop mein milta hai.
            """
        )

# Active knowledge base: course / added source / dono
df = base_df
custom_df = normalize_df(st.session_state.custom_df)
if custom_df is not None:
    if source_choice == "Added Source" or df is None:
        df = custom_df
    elif source_choice == "Both":
        df = pd.concat([df, custom_df], ignore_index=True)
        df = normalize_df(df)

# --------------------------------------------------------------------- main
render_html(
    '<div class="app-title">🎓 RAG AI Teaching Assistant</div>',
    unsafe_allow_html=True,
)
render_html(
    '<div class="app-subtitle">Lecture add karo, summary lo, aur usi lecture '
    "se question pucho — har answer source proof ke saath.</div>",
    unsafe_allow_html=True,
)

tab_ask, tab_add, tab_summary, tab_mindmap, tab_library = st.tabs(
    [
        "💬 Ask Assistant",
        "➕ Add Source",
        "📝 Summary & Study",
        "🧠 Mind Map",
        "📚 College Library",
    ]
)

# ----------------------------------------------------------------- ask tab
with tab_ask:
    if df is None:
        st.info(
            "Pehle **Add Source** tab se ek YouTube lecture link ya PDF/PPT "
            "add karo, phir yahan question pucho."
        )
    else:
        preset_columns = st.columns(len(PRESET_QUESTIONS))
        for column, preset in zip(preset_columns, PRESET_QUESTIONS):
            if column.button(preset, use_container_width=True):
                st.session_state.pending_question = preset.split(" ", 1)[-1]

        with st.expander("🎤 Voice se question pucho"):
            if hasattr(st, "audio_input"):
                recorded = st.audio_input("Bol kar question record karo")
                if recorded is not None and st.button("Voice ko text mein badlo"):
                    with st.spinner("Whisper sun raha hai..."):
                        voice_text, voice_error = transcribe_audio(
                            recorded.getvalue(), suffix=".wav"
                        )
                    if voice_error:
                        st.error(voice_error)
                    else:
                        st.session_state.pending_question = voice_text
                        st.success(f"Suna gaya: {voice_text}")
                        st.rerun()
            else:
                st.caption("Voice input ke liye Streamlit update karo: "
                           "python -m pip install -U streamlit")

        with st.form("ask_form"):
            question = st.text_input(
                "Apna question likho:",
                value=st.session_state.pending_question,
                placeholder="Example: CSS Box Model kya hota hai?",
            )
            ask_clicked = st.form_submit_button("🔍 Answer Dhundho")

        if ask_clicked and question.strip():
            st.session_state.pending_question = ""
            history = st.session_state.history
            search_query = question.strip()
            if is_follow_up(search_query, history):
                search_query = history[-1]["question"] + " " + search_query

            with st.spinner("Lecture mein dhundh raha hoon..."):
                results, search_mode = retrieve(df, search_query, top_k, models)
                prompt = build_prompt(question.strip(), results, language, history)
                answer, used_llm = generate_answer(
                    prompt, results, language, models, model_name=selected_model
                )

            st.session_state.history.append(
                {"question": question.strip(), "answer": answer}
            )
            st.session_state.last_answer = {
                "question": question.strip(),
                "answer": answer,
                "results": results,
                "prompt": prompt,
                "search_mode": search_mode,
                "used_llm": used_llm,
                "model": selected_model,
            }

        last = st.session_state.last_answer
        if last:
            results = last["results"]
            top = results.iloc[0]
            confidence = int(round(float(top["similarity"]) * 100))
            render_html(
                f"""
                <div class="answer-card">
                    <h4>✅ Recommended Answer</h4>
                    <div class="answer-text">{html.escape(last["answer"])}</div>
                    <span class="badge badge-video">📚 {html.escape(str(top["title"]))}</span>
                    <span class="badge badge-time">{source_badge(top)}</span>
                    <span class="badge badge-conf">🎯 Match {confidence}%</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if last.get("used_llm"):
                st.caption(
                    f"🔎 Search: {last.get('search_mode', '')}  |  "
                    f"🤖 Answer model: {last.get('model', '')}"
                )
            else:
                st.warning(
                    "⚠️ Ollama answer model offline hai, isliye proper "
                    "answer nahi bana. Ollama start karke sidebar mein "
                    "model select karo, phir dobara pucho."
                )
            youtube_link = str(top.get("youtube_url") or "")
            if youtube_link:
                watch_url = f"{youtube_link}&t={int(float(top['start']))}s"
                st.markdown(
                    f"▶️ [YouTube par ye topic {top['start_fmt']} se dekho]({watch_url})"
                )

            audio_path = find_audio(top["number"])
            if audio_path:
                st.markdown("**🎧 Audio Lecture Preview**")
                st.audio(audio_path, start_time=int(float(top["start"])))

            st.markdown(f"### 🔎 Top {len(results)} Retrieved Chunks")
            for _, row in results.iterrows():
                match = int(round(float(row["similarity"]) * 100))
                render_html(
                    f"""
                    <div class="chunk-card">
                        <span class="match-badge">{match}% match</span>
                        <b>{html.escape(str(row["title"]))}</b> — {source_badge(row)}
                        <div class="chunk-text">{html.escape(str(row["text"]))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with st.expander("🛠️ RAG Prompt & Pipeline Inspector (Teacher ke liye)"):
                prompt_tab, json_tab = st.tabs(
                    ["Formatted LLM Prompt", "Retrieved Context JSON"]
                )
                with prompt_tab:
                    st.code(last["prompt"], language="text")
                with json_tab:
                    st.json(
                        results[
                            ["number", "title", "start_fmt", "similarity", "text"]
                        ].to_dict(orient="records")
                    )

        if len(st.session_state.history) > 1:
            st.markdown("### 🕘 Chat History")
            for item in reversed(st.session_state.history[:-1]):
                with st.expander(f"❓ {item['question']}"):
                    st.write(item["answer"])

# ----------------------------------------------------------------- add tab
with tab_add:
    st.markdown("### ➕ Apna Lecture / Notes Add Karo")
    st.caption(
        "NotebookLM ki tarah: YouTube lecture ka link daalo ya PDF/DOCX notes "
        "upload karo. System usko padh kar summary dega, phir tum usi source "
        "se question puch sakte ho — answer source proof ke saath milega."
    )

    subject_choice = st.selectbox("Subject (College Library ke liye)", DEFAULT_SUBJECTS)
    custom_subject = st.text_input(
        "Ya naya subject naam likho (optional)", placeholder="Example: Computer Networks"
    )
    subject = custom_subject.strip() or subject_choice

    st.markdown("#### 🎬 YouTube Lecture Link")
    with st.form("youtube_form"):
        youtube_url = st.text_input(
            "YouTube video link:",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        process_video = st.form_submit_button("⚙️ Process & Summarize")

    if process_video and youtube_url.strip():
        video_id = extract_youtube_id(youtube_url)
        if not video_id:
            st.error(
                "Ye sahi YouTube link nahi lag raha. Link aisa hona chahiye: "
                "https://www.youtube.com/watch?v=VIDEO_ID"
            )
        else:
            with st.spinner("Video ke captions la raha hoon..."):
                title = fetch_youtube_title(video_id)
                snippets = fetch_youtube_transcript(video_id)

            if snippets is None:
                st.error(
                    "youtube-transcript-api install nahi hai. Terminal mein chalao: "
                    "python -m pip install youtube-transcript-api"
                )
            elif not snippets:
                st.error(
                    "Is video ke captions nahi mile — captions band ho sakte hain. "
                    "Hindi ya English captions wala lecture try karo."
                )
            else:
                new_df = normalize_df(transcript_to_chunks(snippets, video_id, title))
                new_df["source_type"] = "youtube"
                new_df["subject"] = subject
                save_custom_video(new_df, video_id)
                save_source(subject, title, new_df)
                st.session_state.custom_df = new_df
                st.session_state.custom_title = title
                st.session_state.history = []
                st.session_state.last_answer = None
                with st.spinner("Summary bana raha hoon..."):
                    st.session_state.summary_output = summarize_source(
                        new_df, title, language, "Short Summary",
                        models, selected_model,
                    )
                st.success(
                    f"Ready hai! **{title}** se {len(new_df)} chunks bane aur "
                    f"**{subject}** library mein save ho gaya. Summary neeche hai, "
                    "phir Ask Assistant tab mein is video se question pucho."
                )
                st.markdown(st.session_state.summary_output)

    st.markdown("#### 📄 PDF / DOCX Notes, PPT / TXT Upload")
    uploaded = st.file_uploader(
        "File choose karo", type=["pdf", "docx", "pptx", "txt"]
    )
    if uploaded is not None and st.button("⚙️ Process Document"):
        try:
            with st.spinner("Document padh raha hoon..."):
                doc_df = normalize_df(
                    document_to_chunks(uploaded.name, uploaded.getvalue())
                )
            if len(doc_df) == 0:
                st.error("Is file mein padhne layak text nahi mila.")
            else:
                title = str(doc_df["title"].iloc[0])
                doc_df["subject"] = subject
                save_source(subject, title, doc_df)
                st.session_state.custom_df = doc_df
                st.session_state.custom_title = title
                st.session_state.history = []
                st.session_state.last_answer = None
                with st.spinner("Summary bana raha hoon..."):
                    st.session_state.summary_output = summarize_source(
                        doc_df, title, language, "Short Summary",
                        models, selected_model,
                    )
                st.success(
                    f"Ready hai! **{title}** se {len(doc_df)} chunks bane aur "
                    f"**{subject}** library mein save ho gaya."
                )
                st.markdown(st.session_state.summary_output)
        except ImportError:
            st.error(
                "Document library install nahi hai. Terminal mein chalao: "
                "python -m pip install pypdf python-docx python-pptx"
            )
        except Exception as error:
            st.error(f"Document process nahi ho paya: {error}")

    if st.session_state.custom_df is not None:
        st.info(
            f"Abhi active added source: **{st.session_state.custom_title}** "
            f"({len(st.session_state.custom_df)} chunks). Sidebar se "
            "Course Lectures / Added Source / Both choose kar sakte ho."
        )

# ------------------------------------------------------------- summary tab
with tab_summary:
    st.markdown("### 📝 Summary & Study Tools")
    st.caption(
        "Source choose karo, phir summary, exam notes, quiz ya flashcards banao — "
        "sab kuch sirf usi source ke content se."
    )

    summary_options = {}
    if custom_df is not None:
        summary_options[f"Added Source: {st.session_state.custom_title}"] = (
            custom_df, st.session_state.custom_title,
        )
    if base_df is not None:
        summary_options["Poora Course (saare lectures)"] = (base_df, "Sigma Web Development Course")
        for title in sorted(base_df["title"].astype(str).unique()):
            summary_options[f"Course Lecture: {title}"] = (
                base_df[base_df["title"].astype(str) == title], title,
            )

    if not summary_options:
        st.info("Pehle Add Source tab se ek lecture ya document add karo.")
    else:
        chosen_label = st.selectbox("Source choose karo", list(summary_options.keys()))
        chosen_df, chosen_title = summary_options[chosen_label]
        style = st.selectbox("Summary Style", SUMMARY_STYLES)

        col_summary, col_quiz, col_cards = st.columns(3)
        if col_summary.button("📝 Summary Banao", use_container_width=True):
            with st.spinner("Summary bana raha hoon..."):
                st.session_state.summary_output = summarize_source(
                    chosen_df, chosen_title, language, style,
                    models, selected_model,
                )
        if col_quiz.button("❓ Quiz Banao", use_container_width=True):
            with st.spinner("Quiz bana raha hoon..."):
                st.session_state.quiz_output = generate_quiz(
                    chosen_df, chosen_title, language, models, selected_model
                )
            if not st.session_state.quiz_output:
                st.warning(
                    "Quiz ke liye Qwen model chahiye. Ollama chalu karke "
                    f"`ollama pull {ANSWER_MODEL}` karo, phir dobara try karo."
                )
        if col_cards.button("🃏 Flashcards Banao", use_container_width=True):
            with st.spinner("Flashcards bana raha hoon..."):
                st.session_state.flashcards_output = generate_flashcards(
                    chosen_df, chosen_title, language, models, selected_model
                )

        if st.session_state.summary_output:
            st.markdown("#### 📝 Summary")
            st.markdown(st.session_state.summary_output)

        if st.session_state.quiz_output:
            st.markdown("#### ❓ Quiz — answer choose karke check karo")
            for index, item in enumerate(st.session_state.quiz_output):
                st.markdown(f"**Q{index + 1}. {item['question']}**")
                chosen = st.radio(
                    "Options",
                    item["options"],
                    key=f"quiz_{index}",
                    label_visibility="collapsed",
                )
                if st.button(f"Answer Check Q{index + 1}", key=f"quiz_check_{index}"):
                    correct = item["options"][item["answer_index"]]
                    if chosen == correct:
                        st.success(f"✅ Sahi jawab! {item['explanation']}")
                    else:
                        st.error(
                            f"❌ Galat. Sahi jawab: **{correct}**. {item['explanation']}"
                        )

        if st.session_state.flashcards_output:
            st.markdown("#### 🃏 Flashcards — question par click karke answer dekho")
            for card in st.session_state.flashcards_output:
                with st.expander(f"❓ {card['front']}"):
                    st.write(card["back"])

# ------------------------------------------------------------- mindmap tab
with tab_mindmap:
    st.markdown("### 🧠 Topic Mind Map")
    st.caption(
        "Topic likho — map mein asli subtopics aayenge, har subtopic ke saath "
        "wo video aur timestamp jahan wo cover hua hai."
    )
    if df is None:
        st.info("Pehle ek source add karo, phir mind map banao.")
    else:
        with st.form("mindmap_form"):
            topic = st.text_input(
                "Topic likho:", placeholder="Example: CSS ya HTML ya Flexbox"
            )
            make_map = st.form_submit_button("🧠 Generate Mind Map")

        if make_map and topic.strip():
            with st.spinner("Mind map bana raha hoon..."):
                results, search_mode = retrieve(df, topic.strip(), 20, models)
                data = mindmap_concepts(topic.strip(), df)
                if data is None:
                    data = mindmap_with_llm(
                        topic.strip(), results, models, model_name=selected_model
                    )
                if data is None:
                    data = mindmap_fallback(topic.strip(), results)
            render_mindmap(data)
            st.caption(
                "Jo subtopic lecture mein nahi mila, wo map mein nahi dikhaya "
                "gaya — system sirf source se hi map banata hai."
            )

# ------------------------------------------------------------- library tab
with tab_library:
    st.markdown("### 📚 College Library")
    st.caption(
        "Saare subjects aur unke lectures/notes ek jagah. Koi subject load "
        "karo, phir Ask Assistant mein usi subject se question pucho."
    )

    subjects = list_subjects()
    if subjects:
        for subject_name, source_paths in subjects.items():
            with st.expander(f"📘 {subject_name} ({len(source_paths)} sources)"):
                if st.button(
                    f"Poora {subject_name} load karo", key=f"load_subject_{subject_name}"
                ):
                    loaded = normalize_df(load_subject(subject_name))
                    if loaded is not None:
                        st.session_state.custom_df = loaded
                        st.session_state.custom_title = f"{subject_name} (poora subject)"
                        st.session_state.history = []
                        st.session_state.last_answer = None
                        st.rerun()
                for path in source_paths:
                    source_name = os.path.splitext(os.path.basename(path))[0]
                    col_name, col_load = st.columns([4, 1])
                    col_name.write(f"🎬 {source_name}")
                    if col_load.button("Load", key=f"load_{path}"):
                        loaded = normalize_df(load_source(path))
                        st.session_state.custom_df = loaded
                        st.session_state.custom_title = (
                            str(loaded["title"].iloc[0]) if len(loaded) else source_name
                        )
                        st.session_state.history = []
                        st.session_state.last_answer = None
                        st.rerun()
    else:
        st.info(
            "Library khaali hai. Add Source tab se pehla lecture ya notes "
            "add karo, wo yahan subject ke andar save ho jayega."
        )

    if base_df is not None:
        st.markdown("#### 🎓 Indexed Course Lectures")
        videos = (
            base_df.groupby(["number", "title"], as_index=False)
            .agg(
                chunks=("text", "count"),
                duration=("end", "max"),
            )
        )
        videos["duration"] = videos["duration"].apply(format_timestamp)
        videos = videos.rename(
            columns={
                "number": "Video",
                "title": "Lecture Title",
                "chunks": "Chunks",
                "duration": "Duration",
            }
        )
        try:
            videos = videos.sort_values(
                "Video", key=lambda series: pd.to_numeric(series, errors="coerce")
            )
        except Exception:
            pass
        st.dataframe(videos, use_container_width=True, hide_index=True)
