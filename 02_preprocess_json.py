import os
import json
import numpy as np
import pandas as pd
import ollama
import joblib

client = ollama.Client(host="http://127.0.0.1:11434")

#We could not use this simpler code for creating embeddings bcoz it takes all the chunks at once and our processor cannot proccess this much amount of chunk at once so we need to pass chunks in batches

# def create_embedding(text_list):
#     response = client.embed(
#         model="bge-m3",
#         input=text_list
#     )
#     return response.embeddings

#Passing chunks in batches 
def create_embedding(text_list, batch_size=20):
    all_embeddings = []
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i+batch_size]
        response = client.embed(model="bge-m3", input=batch)
        all_embeddings.extend(response.embeddings)
    return all_embeddings


# Agar 04_merge_chunks.py chala hai to merged chunks (new_jsons) use karo,
# warna original jsons folder use karo
json_folder = "new_jsons" if os.path.isdir("new_jsons") and os.listdir("new_jsons") else "jsons"
jsons = os.listdir(json_folder)  # List all the jsons
my_dicts = []
chunk_id = 0

for json_file in jsons:
    with open(f"{json_folder}/{json_file}") as f:
        content = json.load(f)
    print(f"Creating Embeddings for {json_file}")
    embeddings = create_embedding([c['text'] for c in content['chunks']])
       
    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk) 
# print(my_dicts)

df = pd.DataFrame.from_records(my_dicts) 
#Save this Dataframe
joblib.dump(df, 'embeddings.joblib')
