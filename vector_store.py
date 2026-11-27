
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer

# 1. Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Create sample documents
documents = [
    "Machine learning is a branch of artificial intelligence.",
    "Deep learning uses neural networks.",
    "BERT is a transformer model used in NLP.",
    "Python is a programming language.",
    "FAISS performs vector similarity search."
]

# 3. Generate embeddings
embeddings = model.encode(
    documents,
    normalize_embeddings=True
)

# 4. Convert embeddings into float32
embeddings = np.asarray(
    embeddings,
    dtype="float32"
)

# 5. Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

# 6. Add vectors to FAISS
index.add(embeddings)

# 7. Search query
query = "What is deep learning?"

query_embedding = model.encode(
    [query],
    normalize_embeddings=True
)

query_embedding = np.asarray(
    query_embedding,
    dtype="float32"
)

# 8. Retrieve top 3 similar documents
scores, indices = index.search(
    query_embedding,
    3
)

# 9. Display results
print("Question:", query)

print("\nRelevant documents:")

for score, idx in zip(scores[0], indices[0]):

    print("\nDocument:", documents[idx])
    print("Similarity:", score)
