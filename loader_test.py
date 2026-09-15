from ingest.loader import load_pdf


documents = load_pdf("data/resume.pdf")

print(f"Pages loaded: {len(documents)}")

for i, document in enumerate(documents[:3]):
    print("\n" + "=" * 60)
    print(f"PAGE {i + 1}")
    print("=" * 60)

    print(document.page_content[:1000])

    print("\nMETADATA:")
    print(document.metadata)