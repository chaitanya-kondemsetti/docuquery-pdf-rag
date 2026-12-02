import pickle
import json

with open("faiss_index/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

with open("faiss_index/chunks.json", "w") as f:
    json.dump(chunks, f, indent=4)

print("Total chunks:", len(chunks))

print("chunks.json created successfully.")