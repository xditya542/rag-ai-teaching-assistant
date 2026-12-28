"""UI ke design wale hisse: CSS styles aur HTML dikhane ka helper."""

import streamlit as st


def render_html(html_text, **kwargs):
    """HTML ko Streamlit mein dikhao.

    Har line ke aage wale extra spaces hata dete hain, warna Streamlit
    indented HTML ko code block samajh kar raw code dikha deta hai.
    """
    cleaned = "\n".join(line.strip() for line in html_text.splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_styles():
    """App ki poori CSS styling lagao."""
    render_html(
        """
        <style>
        .app-title {
            font-size: 2.6rem; font-weight: 800; line-height: 1.15;
            background: linear-gradient(90deg, #38bdf8, #818cf8);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            margin-bottom: 0.2rem;
        }
        .app-subtitle { color: #94a3b8; font-size: 1.05rem; margin-bottom: 1.2rem; }
        .answer-card {
            background: #374151; color: #f9fafb; border-radius: 14px;
            padding: 22px 26px; margin: 14px 0;
        }
        .answer-card h4 { color: #7dd3fc; margin: 0 0 10px 0; }
        .answer-text { font-size: 1.12rem; font-weight: 600; white-space: pre-wrap; }
        .badge {
            display: inline-block; border-radius: 8px; padding: 4px 12px;
            margin: 12px 8px 0 0; font-size: 0.85rem; font-weight: 600;
        }
        .badge-video { background: #164e63; color: #7dd3fc; border: 1px solid #0e7490; }
        .badge-time  { background: #4c1d95; color: #c4b5fd; border: 1px solid #7c3aed; }
        .badge-conf  { background: #14532d; color: #86efac; border: 1px solid #16a34a; }
        .chunk-card {
            background: #1f2937; color: #e5e7eb; border-radius: 12px;
            padding: 16px 20px; margin: 10px 0;
        }
        .chunk-text { margin-top: 10px; font-size: 0.98rem; }
        .match-badge {
            float: right; background: #14532d; color: #86efac;
            border: 1px solid #16a34a; border-radius: 8px;
            padding: 3px 12px; font-size: 0.85rem; font-weight: 700;
        }
        .health-ok  { background:#14532d; color:#86efac; border-radius:999px;
                      padding:4px 14px; font-size:0.82rem; font-weight:700; }
        .health-off { background:#fef3c7; color:#d97706; border-radius:999px;
                      padding:4px 14px; font-size:0.82rem; font-weight:700; }
        </style>
        """,
        unsafe_allow_html=True,
    )
