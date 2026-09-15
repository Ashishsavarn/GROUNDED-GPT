from dotenv import load_dotenv
load_dotenv()

import os
from retrieval.retriever import hybrid_search

from generation.qa_chain import (
    build_citations,
    generate_answer,
    correct_answer,
)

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
# STEP 3: BUILD CITATIONS
# ---------------------------------------------------------

citations = build_citations(results)


# ---------------------------------------------------------
# STEP 4: GENERATE ANSWER
# ---------------------------------------------------------

answer, citations = generate_answer(
    query,
    context,
    citations
)


# ---------------------------------------------------------
# STEP 5: VERIFY
# ---------------------------------------------------------

verification = verify_answer(
    query,
    answer,
    context
)


# Handle dictionary response
if isinstance(verification, dict):

    verdict = verification.get(
        "verdict",
        "NOT_SUPPORTED"
    )

else:

    verdict = (
        "SUPPORTED"
        if "VERDICT: SUPPORTED" in verification
        else "NOT_SUPPORTED"
    )


# ---------------------------------------------------------
# STEP 6: CORRECT IF NEEDED
# ---------------------------------------------------------

if verdict == "SUPPORTED":

    final_answer = answer
    final_verification = verification
    verified = True

else:

    final_answer = correct_answer(
        query,
        answer,
        verification,
        context,
    )

    final_verification = verify_answer(
        query,
        final_answer,
        context
    )

    if isinstance(final_verification, dict):

        verified = (
            final_verification.get("verdict")
            == "SUPPORTED"
        )

    else:

        verified = (
            "VERDICT: SUPPORTED"
            in final_verification
        )


# ---------------------------------------------------------
# FINAL OUTPUT
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("GROUNDEDGPT TEST")
print("=" * 60)

print(f"\nQuery: {query}")

print(f"\nAnswer: {final_answer}")

print(f"\nVerified: {verified}")

print("\nCitations:")

for citation in citations:

    print(
        f"[{citation['id']}] "
        f"{citation['source']} - "
        f"Page {citation['page']}"
    )

print("\n" + "=" * 60)

if verified:
    print("TEST PASSED")
else:
    print("TEST FAILED")

print("=" * 60)