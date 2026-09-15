from ingest.embed_store import create_vector_store


collection = create_vector_store("data/resume.pdf")

print("Vector store created successfully.")
print(f"Documents stored: {collection.count()}")