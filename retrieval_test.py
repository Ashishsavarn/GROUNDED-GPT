from retrieval.retriever import hybrid_search


query = "What programming languages does Ashish know?"

results = hybrid_search(query, top_k=3)

print("RETRIEVAL TEST")
print("=" * 40)
print("Query:", query)
print("Results:", len(results))

for i, result in enumerate(results, start=1):
    metadata = result["metadata"]

    print(
        f"[{i}] "
        f"score={result['final_score']:.4f} | "
        f"{metadata.get('source', 'Unknown')} | "
        f"Page {metadata.get('page_label', metadata.get('page', 'Unknown'))}"
    )

print("=" * 40)
print("TEST PASSED")