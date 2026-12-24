import os

files = os.listdir("audios")

for file in files:
    tutorial_number = file.split(".mp3")[0].split("#")[1].strip().split(" ")[0]
    file_name = file.split(" ｜ ")[0].strip()
    
    new_name = f"{tutorial_number}_{file_name}.mp3"
    
    old_path = os.path.join("audios", file)
    new_path = os.path.join("audios", new_name)
    
    if os.path.exists(new_path):
        print(f"Collision! {new_name} already exists, skipping {file}")
        continue
    
    os.rename(old_path, new_path)
    print(f"Renamed: {file} -> {new_name}")