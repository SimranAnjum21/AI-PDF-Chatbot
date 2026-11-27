
def create_chunks(text, chunk_size=50, overlap=10):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = words[start:end]

        chunks.append(" ".join(chunk))

        start += chunk_size - overlap

    return chunks


# Sample text
text = """
Machine learning is a branch of Artificial Intelligence.
It allows computers to learn from data.
Deep learning uses neural networks.
BERT is a transformer model used in NLP.
"""

# Create chunks
result = create_chunks(
    text,
    chunk_size=15,
    overlap=3
)

# Display chunks
for i, chunk in enumerate(result, start=1):

    print(f"\nChunk {i}:")
    print(chunk)
