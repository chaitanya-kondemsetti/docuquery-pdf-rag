from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os

# Read PDF
reader = PdfReader("document.pdf")

text = ""
for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        text += page_text + "\n"

# -------- Chunking --------
chunk_size = 700
overlap = 100

chunks = []

start = 0
while start < len(text):
    end = start + chunk_size
    chunk = text[start:end].strip()

    if chunk:
        chunks.append(chunk)

    start += (chunk_size - overlap)

print(f"Total chunks: {len(chunks)}")

# -------- Embedding Model --------
model = SentenceTransformer("BAAI/bge-base-en-v1.5")

# Generate embeddings
embeddings = model.encode(
    chunks,
    convert_to_numpy=True,
    show_progress_bar=True
).astype("float32")

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Create folder if it doesn't exist
os.makedirs("faiss_index", exist_ok=True)

# Save index
faiss.write_index(index, "faiss_index/index.faiss")

# Save chunks
with open("faiss_index/chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("PDF indexed successfully.")
print(f"Embedding dimension: {dimension}")
print(f"Vectors stored: {index.ntotal}")