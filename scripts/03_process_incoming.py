import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import ollama
import joblib

client = ollama.Client(host="http://127.0.0.1:11434")

# Feature 1: Multilanguage support
# Student apni language choose karta hai, answer usi language mein aata hai.
# Video title hamesha original English mein rehta hai.
LANGUAGES = {
    "1": {
        "name": "English",
        "instruction": "Answer in English only.",
        "format": "This topic is covered in Video #<video_number> - <video_title>, at <start_fmt>.",
        "unrelated": "I can only answer questions related to the course.",
    },
    "2": {
        "name": "Hindi",
        "instruction": "Answer in Hindi (Devanagari script) only. Keep the video title in its original English.",
        "format": "यह टॉपिक वीडियो #<video_number> - <video_title> में <start_fmt> पर कवर किया गया है।",
        "unrelated": "मैं केवल इस course से जुड़े सवालों के जवाब दे सकता हूँ।",
    },
    "3": {
        "name": "Hinglish",
        "instruction": "Answer in Hinglish (Hindi written in Roman/English letters) only. Keep the video title in its original English.",
        "format": "Ye topic Video #<video_number> - <video_title> me <start_fmt> par cover kiya gaya hai.",
        "unrelated": "Main sirf is course se jude sawalon ke jawab de sakta hu.",
    },
    "4": {
        "name": "Marathi",
        "instruction": "Answer in Marathi (Devanagari script) only. Keep the video title in its original English.",
        "format": "हा टॉपिक व्हिडिओ #<video_number> - <video_title> मध्ये <start_fmt> वर कव्हर केला आहे.",
        "unrelated": "मी फक्त या course शी संबंधित प्रश्नांची उत्तरे देऊ शकतो.",
    },
}

# Follow-up question pehchanne wale words
# Example: "isko aur simple me samjhao", "iska example do"
FOLLOW_UP_WORDS = [
    "isko", "isse", "iska", "iski", "isme", "aur", "simple", "example",
    "matlab", "samjhao", "batao", "why", "how", "more", "again",
    "इसे", "इसका", "और", "उदाहरण", "समझाओ",
    "हे", "याचा", "आणखी", "उदाहरण",
]


def create_embedding(text_list, batch_size=20):
    all_embeddings = []
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]
        response = client.embed(model="bge-m3", input=batch)
        all_embeddings.extend(response.embeddings)
    return all_embeddings


def generate_response(prompt):
    response = client.generate(
        model="qwen2.5:3b",  # 8 GB RAM ke liye 3b; 16 GB+ RAM ho to qwen2.5:7b use kar sakte ho
        prompt=prompt,
        stream=False
    )
    return response


def format_timestamp(seconds):
    seconds = int(seconds)
    h, remainder = divmod(seconds, 3600)
    m, s = divmod(remainder, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def is_follow_up(question, chat_history):
    """Chhota question ya follow-up words hon to pichle topic se jodo."""
    if not chat_history:
        return False
    words = question.lower().split()
    if len(words) <= 6:
        return True
    return any(word in question.lower() for word in FOLLOW_UP_WORDS)


df = joblib.load("embeddings.joblib")
all_embeddings = np.vstack(df['embedding'])

print("Choose your language / Apni language choose karo:")
for key, lang in LANGUAGES.items():
    print(f"  {key}. {lang['name']}")
choice = input("Enter number (1-4): ").strip()
selected_language = LANGUAGES.get(choice, LANGUAGES["1"])
print(f"Selected language: {selected_language['name']}")
print("Question pucho. Band karne ke liye 'exit' likho.\n")

# Feature 4: Chat history
# Har question-answer yaad rehta hai, taaki follow-up question chal sake.
chat_history = []

while True:
    incoming_query = input("Ask a Question: ").strip()

    if incoming_query.lower() in ["exit", "quit", "band karo"]:
        print("Bye! Chat history 'chat_history.txt' me save ho gayi hai.")
        break
    if not incoming_query:
        continue

    # Follow-up ho to search mein pichla question bhi jodo,
    # warna sirf naya question search karo
    if is_follow_up(incoming_query, chat_history):
        search_query = chat_history[-1]["question"] + " " + incoming_query
    else:
        search_query = incoming_query

    question_embedding = create_embedding([search_query])[0]
    similarities = cosine_similarity(all_embeddings, [question_embedding]).flatten()

    top_results = 5
    max_indx = similarities.argsort()[::-1][0:top_results]
    new_df = df.loc[max_indx].copy()
    new_df["start_fmt"] = new_df["start"].apply(format_timestamp)
    new_df["end_fmt"] = new_df["end"].apply(format_timestamp)

    if chat_history:
        previous = (
            f"Previous question: {chat_history[-1]['question']}\n"
            f"Previous answer: {chat_history[-1]['answer']}"
        )
    else:
        previous = "No previous question."

    # Feature 2: Answer + explanation dono
    # Pehle lecture se short answer, phir video + timestamp proof ke roop mein
    prompt = f'''I am teaching web development using Sigma web development course. Here are videos subtitle chunks containing video titles, video number, start time, end time, the text at that time:

{new_df[["title", "number", "start_fmt", "end_fmt", "text"]].to_json(orient="records")}
---------------------------------
Previous conversation (only to understand follow-up questions):
{previous}
---------------------------------
user's question : "{incoming_query}"

Answer using ONLY the information in the chunks above. Do not use outside knowledge.
{selected_language['instruction']}
First explain the answer in 3 to 5 short, simple lines.
If this is a follow-up question, connect your answer to the previous topic.
Do not explain your reasoning, do not list out the chunk data, do not repeat the question.
Give the final answer in this exact format:

<your short explanation>
Source: {selected_language['format']}

If multiple videos are relevant, write the explanation once and then list each source on a new line in the same format.
If the question is unrelated to the course, or the chunks do not contain the answer, respond only with: "{selected_language['unrelated']}"
'''

    with open("prompt.txt", "w", encoding="utf-8") as f:
        f.write(prompt)

    response = generate_response(prompt)['response'].strip()
    print(f"\n{response}\n")
    print("-" * 50)

    chat_history.append({"question": incoming_query, "answer": response})

    with open("response.txt", "w", encoding="utf-8") as f:
        f.write(response)

    # Poori chat history file mein save karo
    with open("chat_history.txt", "w", encoding="utf-8") as f:
        for i, item in enumerate(chat_history, start=1):
            f.write(f"Q{i}: {item['question']}\n")
            f.write(f"A{i}: {item['answer']}\n\n")
