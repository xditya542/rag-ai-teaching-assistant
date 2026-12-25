"""Project ki settings: languages, preset questions aur model names."""

LANGUAGES = {
    "English": {
        "instruction": "Answer in English only.",
        "format": "This topic is covered in Video #<video_number> - <video_title>, at <start_fmt>.",
        "unrelated": "I can only answer questions related to the course.",
    },
    "Hindi": {
        "instruction": "Answer in Hindi (Devanagari script) only. Keep the video title in its original English.",
        "format": "यह टॉपिक वीडियो #<video_number> - <video_title> में <start_fmt> पर कवर किया गया है।",
        "unrelated": "मैं केवल इस course से जुड़े सवालों के जवाब दे सकता हूँ।",
    },
    "Hinglish": {
        "instruction": "Answer in Hinglish (Hindi written in Roman/English letters) only. Keep the video title in its original English.",
        "format": "Ye topic Video #<video_number> - <video_title> me <start_fmt> par cover kiya gaya hai.",
        "unrelated": "Main sirf is course se jude sawalon ke jawab de sakta hu.",
    },
    "Marathi": {
        "instruction": "Answer in Marathi (Devanagari script) only. Keep the video title in its original English.",
        "format": "हा टॉपिक व्हिडिओ #<video_number> - <video_title> मध्ये <start_fmt> वर कव्हर केला आहे.",
        "unrelated": "मी फक्त या course शी संबंधित प्रश्नांची उत्तरे देऊ शकतो.",
    },
}

FOLLOW_UP_WORDS = [
    "isko", "isse", "iska", "iski", "isme", "aur", "simple", "example",
    "matlab", "samjhao", "batao", "why", "how", "more", "again",
    "इसे", "इसका", "और", "उदाहरण", "समझाओ", "हे", "याचा", "आणखी",
]

PRESET_QUESTIONS = [
    "🖼️ Where is image tag taught?",
    "💻 Installing VS Code & Setup",
    "📦 CSS Box Model (Margin/Padding)",
    "🏷️ Semantic Tags in HTML",
]

ANSWER_MODEL = "qwen2.5:3b"   # 8 GB RAM ke liye; 16 GB+ ho to qwen2.5:7b
EMBED_MODEL = "bge-m3"


# Summary tab ke styles
SUMMARY_STYLES = ["Short Summary", "Detailed Notes", "Key Points"]

# College Library ke default subjects (naye subject naam likh kar bhi bana sakte ho)
DEFAULT_SUBJECTS = [
    "Web Development",
    "Database",
    "Machine Learning",
    "Data Structures",
    "Operating System",
    "General",
]
