import html
import requests
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="GroundedGPT",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# =========================================================
# CONFIGURATION
# =========================================================

API_URL = "http://127.0.0.1:8000"


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    /* -----------------------------------------------------
       GLOBAL
       ----------------------------------------------------- */

    .stApp {
        background:
            radial-gradient(
                circle at 20% 10%,
                rgba(20, 184, 166, 0.08),
                transparent 30%
            ),
            radial-gradient(
                circle at 80% 90%,
                rgba(59, 130, 246, 0.06),
                transparent 30%
            ),
            #0b0f14;
    }

    .block-container {
        max-width: 900px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }


    /* -----------------------------------------------------
       HEADER
       ----------------------------------------------------- */

    .brand {
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 4px;
    }

    .brand-icon {
        width: 48px;
        height: 48px;
        border-radius: 14px;

        display: flex;
        align-items: center;
        justify-content: center;

        background: rgba(20, 184, 166, 0.10);
        border: 1px solid rgba(20, 184, 166, 0.25);

        font-size: 25px;
    }

    .brand-title {
        font-size: 38px;
        font-weight: 750;
        letter-spacing: -1.5px;
        color: #f8fafc;
    }

    .subtitle {
        margin-left: 62px;
        color: #8b95a5;
        font-size: 14px;
        margin-bottom: 28px;
    }


    /* -----------------------------------------------------
       SECTION LABELS
       ----------------------------------------------------- */

    .section-label {
        color: #94a3b8;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        font-weight: 700;
        margin-bottom: 10px;
    }


    /* -----------------------------------------------------
       CARDS
       ----------------------------------------------------- */

    .card {
        background: rgba(17, 24, 39, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 16px;
        padding: 20px;
        margin-top: 14px;
        backdrop-filter: blur(10px);
    }


    /* -----------------------------------------------------
       ANSWER
       ----------------------------------------------------- */

    .answer-card {
        background: rgba(17, 24, 39, 0.78);
        border: 1px solid rgba(20, 184, 166, 0.18);
        border-left: 3px solid #14b8a6;
        border-radius: 14px;
        padding: 22px;

        color: #e5e7eb;
        font-size: 17px;
        line-height: 1.7;

        margin-top: 12px;
    }


    /* -----------------------------------------------------
       VERIFIED
       ----------------------------------------------------- */

    .verified-card {
        display: flex;
        align-items: center;
        gap: 10px;

        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.20);

        border-radius: 12px;
        padding: 13px 16px;

        margin-top: 14px;

        color: #6ee7b7;
        font-size: 14px;
        font-weight: 600;
    }


    /* -----------------------------------------------------
       UNVERIFIED
       ----------------------------------------------------- */

    .unverified-card {
        display: flex;
        align-items: center;
        gap: 10px;

        background: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.20);

        border-radius: 12px;
        padding: 13px 16px;

        margin-top: 14px;

        color: #fbbf24;
        font-size: 14px;
        font-weight: 600;
    }


    /* -----------------------------------------------------
       SOURCE
       ----------------------------------------------------- */

    .source-card {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.10);

        border-radius: 12px;
        padding: 13px 15px;

        margin-bottom: 8px;
    }

    .source-title {
        color: #e2e8f0;
        font-size: 14px;
        font-weight: 600;
    }

    .source-page {
        color: #64748b;
        font-size: 12px;
        margin-top: 3px;
    }


    /* -----------------------------------------------------
       API STATUS
       ----------------------------------------------------- */

    .status-online {
        display: inline-flex;
        align-items: center;
        gap: 7px;

        color: #6ee7b7;
        font-size: 12px;
        font-weight: 600;
    }

    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34d399;
        box-shadow: 0 0 10px rgba(52, 211, 153, 0.7);
    }


    /* -----------------------------------------------------
       HIDE STREAMLIT ELEMENTS
       ----------------------------------------------------- */

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    header {
        visibility: hidden;
    }


    /* -----------------------------------------------------
       BUTTON
       ----------------------------------------------------- */

    .stButton > button {
        border-radius: 10px;
        min-height: 45px;
        font-weight: 650;
    }


    /* -----------------------------------------------------
       FILE UPLOADER
       ----------------------------------------------------- */

    [data-testid="stFileUploader"] {
        background: rgba(15, 23, 42, 0.55);
        border-radius: 14px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def check_api():
    """
    Check whether the FastAPI backend is reachable.
    """

    try:

        response = requests.get(
            f"{API_URL}/",
            timeout=5,
        )

        return response.status_code == 200

    except Exception:

        return False


def upload_file(uploaded_file):
    """
    Upload a Streamlit file to FastAPI.
    """

    try:

        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "application/pdf",
            )
        }

        response = requests.post(
            f"{API_URL}/upload",
            files=files,
            timeout=180,
        )

        response.raise_for_status()

        return True, response.json()

    except requests.exceptions.Timeout:

        return False, {
            "error": "Upload timed out."
        }

    except requests.exceptions.ConnectionError:

        return False, {
            "error": (
                "Could not connect to the GroundedGPT backend."
            )
        }

    except requests.exceptions.HTTPError as e:

        try:

            detail = response.json().get(
                "detail",
                str(e)
            )

        except Exception:

            detail = str(e)

        return False, {
            "error": detail
        }

    except Exception as e:

        return False, {
            "error": str(e)
        }


def ask_backend(query):
    """
    Send a question to FastAPI.
    """

    try:

        response = requests.post(
            f"{API_URL}/ask",
            json={
                "query": query
            },
            timeout=180,
        )

        response.raise_for_status()

        return True, response.json()

    except requests.exceptions.Timeout:

        return False, {
            "error": "The request timed out."
        }

    except requests.exceptions.ConnectionError:

        return False, {
            "error": (
                "Could not connect to the GroundedGPT backend."
            )
        }

    except requests.exceptions.HTTPError as e:

        try:

            detail = response.json().get(
                "detail",
                str(e)
            )

        except Exception:

            detail = str(e)

        return False, {
            "error": detail
        }

    except Exception as e:

        return False, {
            "error": str(e)
        }


def display_answer(data):
    """
    Display answer, verification and citations.
    """

    answer = data.get(
        "answer",
        "No answer returned."
    )

    verified = data.get(
        "verified",
        False
    )

    citations = data.get(
        "citations",
        []
    )

    verification = data.get(
        "verification",
        {}
    )


    # -----------------------------------------------------
    # ANSWER
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-label">Answer</div>',
        unsafe_allow_html=True,
    )

    safe_answer = html.escape(
        str(answer)
    )

    safe_answer = safe_answer.replace(
        "\n",
        "<br>"
    )

    st.markdown(
        f"""
        <div class="answer-card">
            {safe_answer}
        </div>
        """,
        unsafe_allow_html=True,
    )


    # -----------------------------------------------------
    # VERIFICATION
    # -----------------------------------------------------

    if verified:

        st.markdown(
            """
            <div class="verified-card">
                <span>✓</span>
                <span>
                    Answer verified against the provided documents.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            """
            <div class="unverified-card">
                <span>!</span>
                <span>
                    Answer could not be reliably verified.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


    # -----------------------------------------------------
    # SOURCES
    # -----------------------------------------------------

    if citations:

        st.markdown(
            '<div class="section-label" style="margin-top:28px;">Sources</div>',
            unsafe_allow_html=True,
        )

        for citation in citations:

            source = html.escape(
                str(
                    citation.get(
                        "source",
                        "Unknown source"
                    )
                )
            )

            page = html.escape(
                str(
                    citation.get(
                        "page",
                        "Unknown"
                    )
                )
            )

            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-title">
                        📄 {source}
                    </div>

                    <div class="source-page">
                        Page {page}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


    # -----------------------------------------------------
    # VERIFICATION DETAILS
    # -----------------------------------------------------

    if verification:

        with st.expander(
            "Verification details"
        ):

            verdict = verification.get(
                "verdict",
                "UNKNOWN"
            )

            reason = verification.get(
                "reason",
                "No verification reason available."
            )

            st.write(
                f"**Verdict:** {verdict}"
            )

            st.write(
                f"**Reason:** {reason}"
            )

            unsupported_claims = verification.get(
                "unsupported_claims",
                []
            )

            if unsupported_claims:

                st.write(
                    "**Unsupported claims:**"
                )

                for claim in unsupported_claims:

                    st.write(
                        f"- {claim}"
                    )


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <div class="brand">
        <div class="brand-icon">🛡️</div>
        <div class="brand-title">
            GroundedGPT
        </div>
    </div>

    <div class="subtitle">
        Evidence-grounded question answering
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# API STATUS
# =========================================================

if check_api():

    st.markdown(
        """
        <div class="status-online">
            <span class="status-dot"></span>
            Backend connected
        </div>
        """,
        unsafe_allow_html=True,
    )

else:

    st.warning(
        "GroundedGPT backend is not reachable. "
        "Start FastAPI on port 8000."
    )


st.divider()


# =========================================================
# DOCUMENT UPLOAD
# =========================================================

st.markdown(
    '<div class="section-label">Documents</div>',
    unsafe_allow_html=True,
)

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload one or more PDF documents to index them.",
)


if uploaded_files:

    st.markdown(
        f"**{len(uploaded_files)} document(s) selected**"
    )

    upload_clicked = st.button(
        "Upload & Index Documents",
        type="primary",
        use_container_width=True,
    )

    if upload_clicked:

        for uploaded_file in uploaded_files:

            with st.spinner(
                f"Indexing {uploaded_file.name}..."
            ):

                success, result = upload_file(
                    uploaded_file
                )


            if success:

                st.success(
                    f"{uploaded_file.name} indexed successfully."
                )

            else:

                st.error(
                    f"{uploaded_file.name}: "
                    f"{result.get('error', 'Upload failed.')}"
                )


st.divider()


# =========================================================
# QUESTION
# =========================================================

st.markdown(
    '<div class="section-label">Ask your documents</div>',
    unsafe_allow_html=True,
)

query = st.text_area(
    "Question",
    placeholder=(
        "Ask something about your uploaded documents..."
    ),
    height=100,
    label_visibility="collapsed",
)


# =========================================================
# ASK BUTTON
# =========================================================

ask_clicked = st.button(
    "Ask GroundedGPT",
    type="primary",
    use_container_width=True,
)


if ask_clicked:

    if not query.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        with st.spinner(
            "Retrieving evidence, generating answer and verifying..."
        ):

            success, data = ask_backend(
                query.strip()
            )


        if not success:

            st.error(
                data.get(
                    "error",
                    "Something went wrong."
                )
            )

        else:

            display_answer(
                data
            )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div style="
        text-align:center;
        margin-top:50px;
        color:#475569;
        font-size:12px;
    ">
        GroundedGPT · Answers are generated from retrieved evidence
    </div>
    """,
    unsafe_allow_html=True,
)