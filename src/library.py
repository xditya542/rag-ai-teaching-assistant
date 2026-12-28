"""College Library: subject-wise sources ek jagah.

Future scope wala 'college portal' feature ka local version - har
subject ke andar uske videos/PDF/PPT save hote hain, phir poora
subject load karke usi se question puch sakte ho.

Structure:
    library/
        Web Development/
            css-flexbox-lecture.joblib
            html-notes.joblib
        Database/
            ...
"""

import glob
import os
import re

import joblib
import pandas as pd

LIBRARY_FOLDER = "library"


def _safe_name(name):
    cleaned = re.sub(r"[^A-Za-z0-9 _-]", "", str(name)).strip()
    return cleaned or "General"


def save_source(subject, title, source_df):
    """Ek source (video/document chunks) ko subject library mein save karo."""
    subject_folder = os.path.join(LIBRARY_FOLDER, _safe_name(subject))
    os.makedirs(subject_folder, exist_ok=True)
    file_name = _safe_name(title).lower().replace(" ", "-")[:60] + ".joblib"
    path = os.path.join(subject_folder, file_name)
    joblib.dump(source_df, path)
    return path


def list_subjects():
    """Library mein maujood subjects aur unke sources ki list."""
    subjects = {}
    for subject_folder in sorted(glob.glob(os.path.join(LIBRARY_FOLDER, "*"))):
        if not os.path.isdir(subject_folder):
            continue
        subject = os.path.basename(subject_folder)
        sources = sorted(glob.glob(os.path.join(subject_folder, "*.joblib")))
        if sources:
            subjects[subject] = sources
    return subjects


def load_subject(subject):
    """Ek subject ke saare sources ko ek knowledge base mein jodo."""
    frames = []
    for path in list_subjects().get(subject, []):
        try:
            frame = joblib.load(path)
            if frame is not None and len(frame):
                frames.append(frame)
        except Exception:
            continue
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True)
    if "youtube_url" in combined.columns:
        combined["youtube_url"] = combined["youtube_url"].fillna("")
    return combined


def load_source(path):
    return joblib.load(path)
