from retrieval.retriever import hybrid_search

from generation.qa_chain import generate_answer

from verifier.checker import verify_answer


query = "What programming languages does Ashish know?"


# ---------------------------------------------------------
# STEP 1: RETRIEVE
# ---------------------------------------------------------

results = hybrid_search(
    query,
    top_k=3
)


# ---------------------------------------------------------
# STEP 2: BUILD CONTEXT
# ---------------------------------------------------------

context = "\n\n".join(
    result["document"]
    for result in results
)


# ---------------------------------------------------------
# STEP 3: GENERATE ANSWER
# ---------------------------------------------------------

answer, _ = generate_answer(
    query,
    context,
    []
)


# ---------------------------------------------------------
# STEP 4: VERIFY
# ---------------------------------------------------------

verification = verify_answer(
    query,
    answer,
    context
)


# ---------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("USER QUERY")
print("=" * 60)

print(query)


print("\n" + "=" * 60)
print("GEMINI ANSWER")
print("=" * 60)

print(answer)


print("\n" + "=" * 60)
print("VERIFICATION")
print("=" * 60)

print(
    "VERDICT:",
    verification["verdict"]
)

print(
    "REASON:",
    verification["reason"]
)


if verification["unsupported_claims"]:

    print("\nUNSUPPORTED CLAIMS:")

    for claim in verification["unsupported_claims"]:

        print(
            "-",
            claim
        )


print("\n" + "=" * 60)
print("CONTEXT USED")
print("=" * 60)

print(context)