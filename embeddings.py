from sentence_transformers import SentenceTransformer
#load pretrained embedding model
model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
#sample sentence
text="machine learning is a branch of ai"
#generate embedding
embedding=model.encode(text)
#display embedding
print("original text:",text)
print("embedding:",embedding)
print("Embedding dimensions:", len(embedding))