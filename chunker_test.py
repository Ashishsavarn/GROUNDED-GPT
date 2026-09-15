from ingest.loader import load_pdf
from ingest.chunker import chunk_documents


documents = load_pdf("data/resume.pdf")

chunks = chunk_documents(documents)

print(f"Pages loaded: {len(documents)}")
print(f"Chunks created: {len(chunks)}")

for i, chunk in enumerate(chunks):
    print("\n" + "=" * 60)
    print(f"CHUNK {i + 1}")
    print("=" * 60)

    print(chunk.page_content)

    print("\nMETADATA:")
    print(chunk.metadata)