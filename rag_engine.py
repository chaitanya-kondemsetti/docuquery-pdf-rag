import faiss
import pickle

from groq import Groq
from sentence_transformers import SentenceTransformer

client = Groq(api_key="YOUR_API_KEY")  # Replace with your actual

model = SentenceTransformer("BAAI/bge-base-en-v1.5")

index = faiss.read_index("faiss_index/index.faiss")

with open("faiss_index/chunks.pkl","rb") as f:
    chunks = pickle.load(f)

while True:
    try:

        question = input("\nAsk a question: ")

        if question.lower() == "exit":

            break
        

    except KeyboardInterrupt:

        print("\nProgram stopped.")

        break

    question_embedding = model.encode([question])

    distances, indices = index.search(question_embedding,3)

    context = ""

    for i in indices[0]:
        context += chunks[i] + "\n"

    response = client.chat.completions.create(
        model="meta-llama/llama-prompt-guard-2-86m",
        messages=[
            {
                "role": "system",
                "content":
                "Answer only from the provided PDF context."
            },
            {
                "role": "user",
                "content":
                f"Context:\n{context}\n\nQuestion:{question}"
            }
        ]
    )

    print(
        "\nAnswer:",
        response.choices[0].message.content
    )