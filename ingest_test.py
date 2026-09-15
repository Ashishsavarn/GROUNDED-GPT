from ingest.embed_store import create_vector_store


pdf_path = "data/resume.pdf"

collection = create_vector_store(pdf_path)

print("INGESTION SUCCESS")
print("Documents stored:", collection.count())