from itertools import count

import faiss

index = faiss.read_index("faiss_index/index.faiss")

print("Total vectors:", index.ntotal)
print("Dimension:", index.d)

vector = index.reconstruct(0)

print(vector)