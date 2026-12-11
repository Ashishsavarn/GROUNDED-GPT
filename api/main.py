import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from retrieval.retriever import hybrid_search

from ingest.embed_store import collection, create_vector_store

from generation.qa_chain import (
    build_citations,
    generate_answer,
    correct_answer,
)

from verifier.checker import verify_answer


# =========================================================
# FASTAPI APP
# =========================================================

app = FastAPI(
    title="GroundedGPT",
    description="Grounded RAG Question Answering System",
    version="1.0.0",
)


# =========================================================
# CORS
# =========================================================
#
# The frontend is currently served separately from FastAPI:
#
# http://127.0.0.1:5500
#
# while the backend runs on:
#
# http://127.0.0.1:8000
#
# Browsers treat these as different origins, so CORS
# permission is required.
#
# This does NOT change the RAG/retrieval/verification logic.
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# REQUEST / RESPONSE MODELS
# =========================================================

class QueryRequest(BaseModel):
    query: str


class UploadResponse(BaseModel):
    filename: str
    message: str


# =========================================================
# ROOT ENDPOINT
# =========================================================

@app.get("/")
def root():
    return {
        "message": "GroundedGPT API is running"
    }


@app.get("/workspace", include_in_schema=False)
def workspace():
    return FileResponse(
        Path(__file__).resolve().parents[1] / "groundedgpt-frontend.html"
    )


@app.get("/documents")
def list_documents():
    """List PDFs represented in the persistent index."""
    indexed = collection.get(include=["metadatas"])
    filenames = set()
    for metadata in indexed["metadatas"] or []:
        metadata = metadata or {}
        source = metadata.get("filename") or metadata.get("source")
        if source:
            filenames.add(str(source).replace("\\", "/").rsplit("/", 1)[-1])
    return [{"filename": name} for name in sorted(filenames, key=str.casefold)]


# =========================================================
# DOCUMENT UPLOAD ENDPOINT
# =========================================================

@app.post(
    "/upload",
    response_model=UploadResponse
)
def upload_document(
    file: UploadFile = File(...)
):

    # -----------------------------------------------------
    # VALIDATE FILE
    # -----------------------------------------------------

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No file selected."
        )

    extension = Path(
        file.filename
    ).suffix.lower()

    if extension != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are currently supported."
        )


    # -----------------------------------------------------
    # CREATE UPLOAD DIRECTORY
    # -----------------------------------------------------

    upload_dir = Path(
        "data/uploads"
    )

    upload_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # -----------------------------------------------------
    # CREATE SAFE FILE PATH
    # -----------------------------------------------------

    filename = Path(
        file.filename
    ).name

    file_path = upload_dir / filename


    # -----------------------------------------------------
    # SAVE + INGEST DOCUMENT
    # -----------------------------------------------------

    try:

        with file_path.open("wb") as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )


        # -------------------------------------------------
        # LOAD PDF
        # CHUNK PDF
        # GENERATE EMBEDDINGS
        # STORE IN CHROMADB
        # -------------------------------------------------

        create_vector_store(
            str(file_path)
        )


    except Exception as e:

        if file_path.exists():

            file_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=(
                "Document processing failed: "
                f"{str(e)}"
            )
        )


    finally:

        file.file.close()


    # -----------------------------------------------------
    # SUCCESS RESPONSE
    # -----------------------------------------------------

    return UploadResponse(
        filename=filename,
        message=(
            "Document uploaded and indexed successfully."
        )
    )


# =========================================================
# ASK QUESTION ENDPOINT
# =========================================================

@app.post("/ask")
def ask_question(
    request: QueryRequest
):

    query = request.query


    # -----------------------------------------------------
    # VALIDATE QUERY
    # -----------------------------------------------------

    if not query.strip():

        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty."
        )


    # -----------------------------------------------------
    # STEP 1: RETRIEVE
    # -----------------------------------------------------

    results = hybrid_search(
        query,
        top_k=3
    )


    # -----------------------------------------------------
    # HANDLE EMPTY KNOWLEDGE BASE
    # -----------------------------------------------------

    if not results:

        return {
            "query": query,
            "answer": (
                "The information is not available "
                "in the provided documents."
            ),
            "citations": [],
            "verified": True,
            "verification": {
                "verdict": "SUPPORTED",
                "reason": (
                    "No indexed document content was "
                    "available for this question."
                ),
                "unsupported_claims": [],
            },
        }


    # -----------------------------------------------------
    # STEP 2: BUILD CONTEXT
    # -----------------------------------------------------

    context = "\n\n".join(
        result["document"]
        for result in results
    )


    # -----------------------------------------------------
    # STEP 3: BUILD CITATIONS
    # -----------------------------------------------------

    citations = build_citations(
        results
    )


    # -----------------------------------------------------
    # STEP 4: GENERATE ANSWER
    # -----------------------------------------------------

    answer, citations = generate_answer(
        query,
        context,
        citations
    )


    # -----------------------------------------------------
    # STEP 5: VERIFY INITIAL ANSWER
    # -----------------------------------------------------

    verification = verify_answer(
        query,
        answer,
        context
    )


    # -----------------------------------------------------
    # STEP 6: CHECK VERIFICATION
    # -----------------------------------------------------

    if verification.get(
        "verdict"
    ) == "SUPPORTED":

        final_answer = answer

        final_verification = verification

        verified = True


    else:

        # -------------------------------------------------
        # STEP 7: CORRECT UNSUPPORTED ANSWER
        # -------------------------------------------------

        final_answer = correct_answer(
            query,
            answer,
            verification,
            context,
        )


        # -------------------------------------------------
        # STEP 8: VERIFY CORRECTED ANSWER
        # -------------------------------------------------

        final_verification = verify_answer(
            query,
            final_answer,
            context
        )

        verified = (
            final_verification.get(
                "verdict"
            ) == "SUPPORTED"
        )


    # -----------------------------------------------------
    # STEP 9: FINAL SAFETY CHECK
    # -----------------------------------------------------

    if not verified:

        final_answer = (
            "The information could not be reliably "
            "verified from the provided documents."
        )


    # -----------------------------------------------------
    # FINAL RESPONSE
    # -----------------------------------------------------

    return {
        "query": query,
        "answer": final_answer,
        "citations": citations,
        "verified": verified,
        "verification": final_verification,
    }
