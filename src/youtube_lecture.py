"""Add YouTube Lecture feature: link se captions la kar chunks banao.

Video download nahi hota, sirf captions use hote hain, isliye
naya lecture seconds mein knowledge base mein jud jata hai.
"""

import glob
import json
import os
import re

import joblib
import pandas as pd


def extract_youtube_id(url):
    """YouTube link se video ID nikalo (watch / youtu.be / shorts teeno chalte hain)."""
    url = (url or "").strip()
    patterns = [
        r"(?:youtube\.com/watch\?[^#]*v=)([A-Za-z0-9_-]{11})",
        r"(?:youtu\.be/)([A-Za-z0-9_-]{11})",
        r"(?:youtube\.com/shorts/)([A-Za-z0-9_-]{11})",
        r"(?:youtube\.com/live/)([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def fetch_youtube_title(video_id):
    """Bina API key ke video ka title lao (YouTube oEmbed se)."""
    import urllib.request

    oembed_url = (
        "https://www.youtube.com/oembed?url="
        f"https://www.youtube.com/watch?v={video_id}&format=json"
    )
    try:
        with urllib.request.urlopen(oembed_url, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data.get("title") or f"YouTube Video {video_id}"
    except Exception:
        return f"YouTube Video {video_id}"


def fetch_youtube_transcript(video_id):
    """Video ke captions lao. Pehle Hindi, phir English try karo.

    Returns: [{"text": ..., "start": seconds, "duration": seconds}, ...]
    Captions band hon to khaali list.
    """
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return None  # library hi install nahi hai

    languages = ["hi", "en", "en-IN", "hi-IN"]

    # Naya version (1.x): YouTubeTranscriptApi().fetch(...)
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=languages)
        snippets = []
        for item in fetched:
            if isinstance(item, dict):
                snippets.append(
                    {
                        "text": item.get("text", ""),
                        "start": float(item.get("start", 0)),
                        "duration": float(item.get("duration", 0)),
                    }
                )
            else:
                snippets.append(
                    {
                        "text": getattr(item, "text", ""),
                        "start": float(getattr(item, "start", 0)),
                        "duration": float(getattr(item, "duration", 0)),
                    }
                )
        if snippets:
            return snippets
    except Exception:
        pass

    # Purana version (0.x): YouTubeTranscriptApi.get_transcript(...)
    try:
        raw = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
        return [
            {
                "text": item.get("text", ""),
                "start": float(item.get("start", 0)),
                "duration": float(item.get("duration", 0)),
            }
            for item in raw
        ]
    except Exception:
        return []


def transcript_to_chunks(snippets, video_id, title, max_words=170, overlap_words=40):
    """Captions ko bade overlap wale chunks mein jodo.

    Pehle 5-5 caption ke chhote tukde bante the, isliye answer mein
    sirf keyword wali line aati thi. Ab har chunk lagbhag 170 words ka
    hai aur agla chunk 40 words peeche se shuru hota hai, taaki LLM ko
    poora context mile aur wo proper answer bana sake.
    """
    words = []  # (word, start, end)
    for snippet in snippets:
        text = snippet["text"].replace("\n", " ").strip()
        start = float(snippet["start"])
        end = start + float(snippet.get("duration", 0))
        for word in text.split():
            words.append((word, start, end))
    rows = []
    if not words:
        return pd.DataFrame(rows)
    step = max(1, max_words - overlap_words)
    for i in range(0, len(words), step):
        group = words[i:i + max_words]
        if len(group) < 8 and rows:
            break
        rows.append(
            {
                "number": f"YT-{video_id[:6]}",
                "title": title,
                "start": group[0][1],
                "end": group[-1][2],
                "text": " ".join(w for w, _, _ in group),
                "embedding": [0.0] * 384,
                "youtube_url": f"https://www.youtube.com/watch?v={video_id}",
                "youtube_id": video_id,
                "source_type": "youtube",
                "source_label": "",
            }
        )
        if i + max_words >= len(words):
            break
    return pd.DataFrame(rows)


def save_custom_video(custom_df, video_id):
    os.makedirs("user_videos", exist_ok=True)
    path = os.path.join("user_videos", f"{video_id}.joblib")
    joblib.dump(custom_df, path)
    return path


def list_saved_videos():
    saved = {}
    for path in sorted(glob.glob(os.path.join("user_videos", "*.joblib"))):
        video_id = os.path.splitext(os.path.basename(path))[0]
        saved[video_id] = path
    return saved
