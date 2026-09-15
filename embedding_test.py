from sentence_transformers import SentenceTransformer


model = SentenceTransformer("BAAI/bge-small-en-v1.5")

text = "Python is a programming language."

embedding = model.encode(text)

print("Embedding created successfully.")
print(f"Vector dimensions: {len(embedding)}")
print(f"First 10 values: {embedding[:10]}")