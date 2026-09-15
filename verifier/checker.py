import os
import json

from dotenv import load_dotenv
from groq import Groq
from groq import APIConnectionError, APITimeoutError, APIStatusError


# =========================================================
# LOAD ENVIRONMENT
# =========================================================

load_dotenv()


# =========================================================
# GROQ CONFIGURATION
# =========================================================

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY environment variable is not set."
    )


client = Groq(
    api_key=api_key,
    timeout=30.0,
)


MODEL_NAME = "openai/gpt-oss-20b"


# =========================================================
# VERIFY ANSWER
# =========================================================

def verify_answer(query, answer, context):
    """
    Verify whether the generated answer is fully supported
    by the retrieved context.

    Returns a structured dictionary.

    Network/API failures are handled safely so that the
    FastAPI application does not crash with HTTP 500.
    """

    # -----------------------------------------------------
    # BUILD VERIFICATION PROMPT
    # -----------------------------------------------------

    prompt = f"""
You are GroundedGPT's verification system.

Your job is to determine whether the GENERATED ANSWER
is fully supported by the RETRIEVED CONTEXT.

IMPORTANT RULES:

1. Use ONLY the provided context.
2. Do NOT use outside knowledge.
3. Every important claim in the answer must be directly
   supported by the context.
4. Do NOT treat a course, certification, training program,
   or educational subject as automatic proof of a skill.
5. A technology or programming language mentioned only in
   a certification/course is NOT enough to conclude that
   the person knows or uses it.
6. Give higher confidence to information explicitly listed
   under sections such as:
   - Technical Skills
   - Languages
   - Programming Languages
   - Skills
   - Experience
7. A technology used in a project can support a claim that
   the person worked with that technology.
8. If even one important claim is unsupported, verdict
   must be NOT_SUPPORTED.
9. Do not infer facts beyond what the context supports.
10. If the answer is completely supported, use SUPPORTED.
11. If the answer contains unsupported claims, use
    NOT_SUPPORTED.
12. Keep the reason concise.
13. Return ONLY valid JSON.

USER QUESTION:
{query}

GENERATED ANSWER:
{answer}

RETRIEVED CONTEXT:
{context}

Return ONLY valid JSON.

Required format:

{{
    "verdict": "SUPPORTED",
    "reason": "Brief explanation.",
    "unsupported_claims": []
}}

OR:

{{
    "verdict": "NOT_SUPPORTED",
    "reason": "Brief explanation.",
    "unsupported_claims": [
        "Unsupported claim here"
    ]
}}
"""

    # =====================================================
    # CALL GROQ
    # =====================================================

    try:

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0,
        )

    # -----------------------------------------------------
    # NETWORK / CONNECTION ERROR
    # -----------------------------------------------------

    except APIConnectionError as e:

        print(
            "WARNING: Groq connection failed:",
            str(e)
        )

        return {
            "verdict": "NOT_SUPPORTED",
            "reason": (
                "The verification service could not be "
                "reached. The answer could not be reliably "
                "verified."
            ),
            "unsupported_claims": [],
            "error": "VERIFIER_CONNECTION_ERROR",
        }

    # -----------------------------------------------------
    # TIMEOUT ERROR
    # -----------------------------------------------------

    except APITimeoutError as e:

        print(
            "WARNING: Groq request timed out:",
            str(e)
        )

        return {
            "verdict": "NOT_SUPPORTED",
            "reason": (
                "The verification service timed out. "
                "The answer could not be reliably verified."
            ),
            "unsupported_claims": [],
            "error": "VERIFIER_TIMEOUT",
        }

    # -----------------------------------------------------
    # GROQ API ERROR
    # -----------------------------------------------------

    except APIStatusError as e:

        print(
            "WARNING: Groq API error:",
            str(e)
        )

        return {
            "verdict": "NOT_SUPPORTED",
            "reason": (
                "The verification service returned an "
                "error. The answer could not be reliably "
                "verified."
            ),
            "unsupported_claims": [],
            "error": "VERIFIER_API_ERROR",
        }

    # -----------------------------------------------------
    # UNEXPECTED ERROR
    # -----------------------------------------------------

    except Exception as e:

        print(
            "WARNING: Unexpected verifier error:",
            str(e)
        )

        return {
            "verdict": "NOT_SUPPORTED",
            "reason": (
                "The verification service encountered an "
                "unexpected error. The answer could not "
                "be reliably verified."
            ),
            "unsupported_claims": [],
            "error": "VERIFIER_UNKNOWN_ERROR",
        }


    # =====================================================
    # EXTRACT MODEL RESPONSE
    # =====================================================

    try:

        raw_response = (
            response
            .choices[0]
            .message
            .content
            .strip()
        )

    except Exception as e:

        print(
            "WARNING: Could not read verifier response:",
            str(e)
        )

        return {
            "verdict": "NOT_SUPPORTED",
            "reason": (
                "The verifier returned an unreadable "
                "response."
            ),
            "unsupported_claims": [],
            "error": "VERIFIER_INVALID_RESPONSE",
        }


    # =====================================================
    # PARSE JSON
    # =====================================================

    try:

        verification = json.loads(
            raw_response
        )

    except json.JSONDecodeError:

        # -------------------------------------------------
        # Sometimes models wrap JSON in markdown.
        # Try extracting the JSON object.
        # -------------------------------------------------

        try:

            start = raw_response.find("{")
            end = raw_response.rfind("}")

            if (
                start != -1
                and end != -1
                and end > start
            ):

                json_text = raw_response[
                    start:end + 1
                ]

                verification = json.loads(
                    json_text
                )

            else:

                raise ValueError(
                    "No JSON object found."
                )

        except Exception:

            print(
                "WARNING: Verifier returned malformed JSON:",
                raw_response
            )

            verification = {
                "verdict": "NOT_SUPPORTED",
                "reason": (
                    "Verifier returned an invalid "
                    "response."
                ),
                "unsupported_claims": [],
            }


    # =====================================================
    # ENSURE DICTIONARY
    # =====================================================

    if not isinstance(
        verification,
        dict
    ):

        verification = {
            "verdict": "NOT_SUPPORTED",
            "reason": (
                "Verifier returned an invalid "
                "response format."
            ),
            "unsupported_claims": [],
        }


    # =====================================================
    # NORMALIZE VERDICT
    # =====================================================

    verdict = verification.get(
        "verdict",
        "NOT_SUPPORTED"
    )

    if not isinstance(
        verdict,
        str
    ):

        verdict = "NOT_SUPPORTED"

    verdict = verdict.upper().strip()

    if verdict not in [
        "SUPPORTED",
        "NOT_SUPPORTED",
    ]:

        verdict = "NOT_SUPPORTED"

    verification["verdict"] = verdict


    # =====================================================
    # NORMALIZE REASON
    # =====================================================

    reason = verification.get(
        "reason",
        ""
    )

    if not isinstance(
        reason,
        str
    ):

        reason = str(reason)

    verification["reason"] = reason


    # =====================================================
    # NORMALIZE UNSUPPORTED CLAIMS
    # =====================================================

    unsupported_claims = verification.get(
        "unsupported_claims",
        []
    )

    if not isinstance(
        unsupported_claims,
        list
    ):

        unsupported_claims = [
            str(unsupported_claims)
        ]

    verification[
        "unsupported_claims"
    ] = unsupported_claims


    # =====================================================
    # RETURN RESULT
    # =====================================================

    return verification