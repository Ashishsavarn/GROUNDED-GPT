import json
from pathlib import Path

import requests


# =========================================================
# CONFIGURATION
# =========================================================

API_URL = "http://127.0.0.1:8000/ask"

TESTSET_PATH = (
    Path(__file__).parent / "testset.json"
)


# =========================================================
# LOAD TEST SET
# =========================================================

def load_testset():

    with TESTSET_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# =========================================================
# NORMALIZE TEXT
# =========================================================

def normalize(text):

    return " ".join(
        str(text).lower().split()
    )


# =========================================================
# CHECK KEYWORDS
# =========================================================

def check_keywords(
    answer,
    expected_keywords
):

    normalized_answer = normalize(
        answer
    )

    matched = []
    missing = []

    for keyword in expected_keywords:

        if normalize(keyword) in normalized_answer:

            matched.append(
                keyword
            )

        else:

            missing.append(
                keyword
            )

    return (
        len(missing) == 0,
        matched,
        missing,
    )


# =========================================================
# CHECK UNSUPPORTED RESPONSE
# =========================================================

def contains_unavailable_response(
    answer
):

    normalized_answer = normalize(
        answer
    )

    unavailable_phrases = [

        "not available",

        "not mentioned",

        "not provided",

        "cannot be determined",

        "information is not available",

        "information is not provided",

        "not found in the provided",

        "provided documents do not",

        "does not contain",

        "no information",
    ]

    return any(
        phrase in normalized_answer
        for phrase in unavailable_phrases
    )


# =========================================================
# CHECK ANSWER TYPE
# =========================================================

def check_answer_type(
    test,
    response
):

    expected_type = test.get(
        "expected_answer_type"
    )

    verified = response.get(
        "verified",
        False
    )

    answer = response.get(
        "answer",
        ""
    )


    # -----------------------------------------------------
    # SUPPORTED
    # -----------------------------------------------------

    if expected_type == "supported":

        if not verified:

            return (
                False,
                "Expected a verified answer."
            )

        return (
            True,
            "Answer was verified as supported."
        )


    # -----------------------------------------------------
    # UNSUPPORTED
    # -----------------------------------------------------

    if expected_type == "unsupported":

        if not contains_unavailable_response(
            answer
        ):

            return (
                False,
                "Expected the system to identify "
                "the information as unavailable."
            )


        if not verified:

            return (
                False,
                "Unsupported response was not verified."
            )


        return (
            True,
            "System correctly identified "
            "the information as unavailable."
        )


    return (
        False,
        f"Unknown expected_answer_type: "
        f"{expected_type}"
    )


# =========================================================
# RUN SINGLE TEST
# =========================================================

def run_test(test):

    test_id = test.get(
        "id",
        "unknown"
    )

    query = test.get(
        "query",
        ""
    )

    expected_keywords = test.get(
        "expected_keywords",
        []
    )


    # -----------------------------------------------------
    # API REQUEST
    # -----------------------------------------------------

    try:

        response = requests.post(
            API_URL,
            json={
                "query": query
            },
            timeout=180,
        )

    except requests.exceptions.RequestException as e:

        return {
            "id": test_id,
            "query": query,
            "passed": False,
            "error": (
                "Could not connect to API: "
                f"{e}"
            ),
        }


    # -----------------------------------------------------
    # HTTP ERROR
    # -----------------------------------------------------

    if response.status_code != 200:

        return {
            "id": test_id,
            "query": query,
            "passed": False,
            "error": (
                f"API returned HTTP "
                f"{response.status_code}: "
                f"{response.text}"
            ),
        }


    # -----------------------------------------------------
    # JSON RESPONSE
    # -----------------------------------------------------

    try:

        data = response.json()

    except ValueError:

        return {
            "id": test_id,
            "query": query,
            "passed": False,
            "error": "API returned invalid JSON.",
        }


    answer = data.get(
        "answer",
        ""
    )

    verified = data.get(
        "verified",
        False
    )

    citations = data.get(
        "citations",
        []
    )


    # -----------------------------------------------------
    # ANSWER TYPE
    # -----------------------------------------------------

    type_passed, type_reason = (
        check_answer_type(
            test,
            data
        )
    )


    # -----------------------------------------------------
    # KEYWORDS
    # -----------------------------------------------------

    keyword_passed = True

    matched_keywords = []
    missing_keywords = []


    if expected_keywords:

        (
            keyword_passed,
            matched_keywords,
            missing_keywords,
        ) = check_keywords(
            answer,
            expected_keywords
        )


    # -----------------------------------------------------
    # FINAL RESULT
    # -----------------------------------------------------

    passed = (
        type_passed
        and keyword_passed
    )


    return {
        "id": test_id,
        "query": query,
        "passed": passed,
        "verified": verified,
        "answer": answer,
        "citations_count": len(citations),
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "reason": type_reason,
    }


# =========================================================
# PRINT RESULT
# =========================================================

def print_result(
    index,
    total,
    result
):

    status = (
        "PASS"
        if result["passed"]
        else "FAIL"
    )

    print()
    print(
        f"[{index}/{total}] {status}"
    )

    print(
        f"Test: {result['id']}"
    )

    print(
        f"Query: {result['query']}"
    )


    if result["passed"]:

        print(
            f"Verified: "
            f"{result.get('verified')}"
        )

        print(
            f"Citations: "
            f"{result.get('citations_count', 0)}"
        )

        print(
            f"Reason: "
            f"{result.get('reason', '')}"
        )

    else:

        if "error" in result:

            print(
                f"ERROR: "
                f"{result['error']}"
            )

        else:

            print(
                f"Answer: "
                f"{result.get('answer', '')}"
            )

            print(
                f"Verified: "
                f"{result.get('verified')}"
            )

            print(
                f"Missing keywords: "
                f"{result.get('missing_keywords', [])}"
            )

            print(
                f"Reason: "
                f"{result.get('reason', '')}"
            )


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "=" * 60
    )

    print(
        "GROUNDEDGPT EVALUATION"
    )

    print(
        "=" * 60
    )

    print(
        f"API: {API_URL}"
    )

    print()


    # -----------------------------------------------------
    # LOAD TESTS
    # -----------------------------------------------------

    try:

        tests = load_testset()

    except Exception as e:

        print(
            "Failed to load testset:"
        )

        print(e)

        return 1


    if not tests:

        print(
            "No evaluation tests found."
        )

        return 1


    print(
        f"Loaded {len(tests)} tests."
    )


    # -----------------------------------------------------
    # RUN TESTS
    # -----------------------------------------------------

    results = []


    for index, test in enumerate(
        tests,
        start=1
    ):

        result = run_test(
            test
        )

        results.append(
            result
        )

        print_result(
            index,
            len(tests),
            result
        )


    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    passed = sum(
        1
        for result in results
        if result["passed"]
    )

    failed = (
        len(results) - passed
    )


    accuracy = (
        passed / len(results) * 100
        if results
        else 0
    )


    print()
    print(
        "=" * 60
    )

    print(
        "EVALUATION SUMMARY"
    )

    print(
        "=" * 60
    )

    print(
        f"Total tests : {len(results)}"
    )

    print(
        f"Passed      : {passed}"
    )

    print(
        f"Failed      : {failed}"
    )

    print(
        f"Accuracy    : {accuracy:.1f}%"
    )


    # -----------------------------------------------------
    # FINAL STATUS
    # -----------------------------------------------------

    if failed == 0:

        print()
        print(
            "ALL TESTS PASSED"
        )

        print(
            "=" * 60
        )

        return 0


    print()
    print(
        "SOME TESTS FAILED"
    )

    print(
        "=" * 60
    )

    return 1


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    raise SystemExit(
        main()
    )