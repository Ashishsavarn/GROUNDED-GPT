from retrieval.retriever import (
    semantic_search,
    bm25_search,
    hybrid_search,
)


query = "What programming languages does Ashish know?"


print("\n" + "=" * 60)
print("USER QUERY")
print("=" * 60)
print(query)


# -----------------------------
# Semantic Search
# -----------------------------

semantic_results = semantic_search(
    query,
    top_k=3
)

print("\n" + "=" * 60)
print("SEMANTIC SEARCH RESULTS")
print("=" * 60)

for i, document in enumerate(
    semantic_results["documents"][0]
):
    print(f"\n--- RESULT {i + 1} ---")
    print(document)


# -----------------------------
# BM25 Search
# -----------------------------

bm25_results = bm25_search(
    query,
    top_k=3
)

print("\n" + "=" * 60)
print("BM25 SEARCH RESULTS")
print("=" * 60)

for i, result in enumerate(bm25_results):
    print(f"\n--- RESULT {i + 1} ---")
    print(f"BM25 Score: {result['score']}")
    print(result["document"])

# -----------------------------
# Hybrid Search
# -----------------------------

hybrid_results = hybrid_search(
    query,
    top_k=3
)

print("\n" + "=" * 60)
print("HYBRID SEARCH RESULTS")
print("=" * 60)

for i, result in enumerate(hybrid_results):

    print(f"\n--- RESULT {i + 1} ---")

    print(
        f"Semantic Score: "
        f"{result['semantic_score']:.4f}"
    )

    print(
        f"BM25 Score: "
        f"{result['bm25_score']:.4f}"
    )

    print(
        f"Final Score: "
        f"{result['final_score']:.4f}"
    )

    print(result["document"])