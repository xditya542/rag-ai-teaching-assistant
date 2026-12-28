"""Chhote helper functions jo har feature mein kaam aate hain."""

from .config import FOLLOW_UP_WORDS


def format_timestamp(seconds):
    seconds = int(float(seconds))
    h, remainder = divmod(seconds, 3600)
    m, s = divmod(remainder, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def is_follow_up(question, history):
    if not history:
        return False
    if len(question.split()) <= 6:
        return True
    return any(word in question.lower() for word in FOLLOW_UP_WORDS)
