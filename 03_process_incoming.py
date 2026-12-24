import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import ollama
import joblib

client = ollama.Client(host="http://127.0.0.1:11434")

def create_embedding(text_list, batch_size=20):
    all_embeddings = []
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i+batch_size]
        response = client.embed(model="bge-m3", input=batch)
        all_embeddings.extend(response.embeddings)
    return all_embeddings

def generate_response(prompt):
    response = client.generate(
        model="qwen2.5:7b",
        prompt=prompt,
        stream=False
    )
    print(response)
    return response

def format_timestamp(seconds):
    seconds = int(seconds)
    h, remainder = divmod(seconds, 3600)
    m, s = divmod(remainder, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"

df = joblib.load("embeddings.joblib")

incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0] 

# Find similarities of question_embedding with other embeddings

similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
print(similarities)

top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]
print(max_indx)

new_df = df.loc[max_indx].copy()

new_df["start_fmt"] = new_df["start"].apply(format_timestamp)
new_df["end_fmt"] = new_df["end"].apply(format_timestamp)
print(new_df[["title", "number", "text"]])

prompt = f'''I am teaching web development using Sigma web development course. Here are videos subtitle chunks containing video titles, video number, start time, end time, the text at that time:

{new_df[["title", "number", "start_fmt", "end_fmt", "text"]].to_json(orient="records")}
---------------------------------
user's question : "{incoming_query}"

Answer the question directly and concisely using ONLY the information above. 
Do not explain your reasoning, do not list out the chunk data, do not repeat the question.
Just give the final answer in this exact format:

"This topic is covered in Video #<video_number> - <video_title>, at <start_fmt>."

Example: "This topic is covered in Video #12 - CSS Flexbox, at 08:59."

If multiple videos are relevant, list each one on a new line in the same format.
If the question is unrelated to the course, respond only with: "I can only answer questions related to the course."
'''

with open("prompt.txt", "w") as f:
    f.write(prompt)

response = generate_response(prompt)['response']
print(response)

with open("response.txt", "w") as f:
    f.write(response)
