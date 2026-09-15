from retrieval.retriever import hybrid_search
from generation.qa_chain import (
    build_citations,
    generate_answer,
)


query = "What programming languages does Ashish know?"


# Retrieve relevant chunks
results = hybrid_search(
    query,
    top_k=3
)


# Build context
context = "\n\n".join(
    result["document"]
    for result in results
)


# Build citations
citations = build_citations(
    results
)


# Generate answer
answer, citations = generate_answer(
    query,
    context,
    citations
)


print("\n" + "=" * 60)
print("USER QUERY")
print("=" * 60)
print(query)


print("\n" + "=" * 60)
print("GENERATED ANSWER")
print("=" * 60)
print(answer)


print("\n" + "=" * 60)
print("CITATIONS")
print("=" * 60)

for citation in citations:

    print(
        f"[{citation['id']}] "
        f"{citation['source']} "
        f"- Page {citation['page']}"
    )


print("\n" + "=" * 60)
print("CONTEXT USED")
print("=" * 60)
print(context)