import re

import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


# =========================================================
# CONFIGURATION
# =========================================================

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CHROMA_PATH = "chroma_db"

COLLECTION_NAME = "groundedgpt"

DEFAULT_TOP_K = 3

# Retrieve more candidates before combining/reranking.
RETRIEVAL_CANDIDATES = 10

# Hybrid weighting.
SEMANTIC_WEIGHT = 0.60
BM25_WEIGHT = 0.40


# =========================================================
# LOAD EMBEDDING MODEL
# =========================================================

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)


# =========================================================
# CONNECT TO CHROMADB
# =========================================================

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = client.get_collection(
    name=COLLECTION_NAME
)


# =========================================================
# BM25 STATE
# =========================================================

documents = []
metadatas = []
ids = []

bm25 = None

# Signature of the data currently used by BM25.
# This allows us to detect when new documents are uploaded.
_index_signature = None


# =========================================================
# TEXT TOKENIZATION
# =========================================================

def tokenize(text):
    """
    Normalize text for BM25.

    Converts text to lowercase and keeps
    meaningful words/numbers.
    """

    text = text.lower()

    tokens = re.findall(
        r"\b[a-zA-Z0-9+#.]+\b",
        text
    )

    return tokens


# =========================================================
# LOAD CURRENT CHROMADB DATA
# =========================================================

def load_current_documents():
    """
    Load the latest documents directly from ChromaDB.

    This is intentionally called dynamically so that
    newly uploaded documents become available without
    restarting the API server.
    """

    stored_data = collection.get(
        include=[
            "documents",
            "metadatas",
        ]
    )

    current_documents = stored_data.get(
        "documents",
        []
    )

    current_metadatas = stored_data.get(
        "metadatas",
        []
    )

    current_ids = stored_data.get(
        "ids",
        []
    )

    return (
        current_documents,
        current_metadatas,
        current_ids,
    )


# =========================================================
# CREATE INDEX SIGNATURE
# =========================================================

def create_index_signature(
    current_documents,
    current_ids
):
    """
    Create a lightweight signature representing the
    current ChromaDB contents.

    We include both IDs and document text so that the
    index is refreshed if either documents are added,
    removed, or modified.
    """

    return tuple(
        sorted(
            zip(
                current_ids,
                current_documents
            )
        )
    )


# =========================================================
# SYNCHRONIZE BM25 INDEX
# =========================================================

def sync_bm25_index():
    """
    Synchronize the in-memory BM25 index with ChromaDB.

    If the database has not changed, the existing BM25
    index is reused.

    If documents have been uploaded/removed/changed,
    BM25 is rebuilt automatically.
    """

    global documents
    global metadatas
    global ids
    global bm25
    global _index_signature

    (
        current_documents,
        current_metadatas,
        current_ids,
    ) = load_current_documents()

    current_signature = create_index_signature(
        current_documents,
        current_ids
    )

    # -----------------------------------------------------
    # Nothing changed
    # -----------------------------------------------------

    if current_signature == _index_signature:

        return


    # -----------------------------------------------------
    # Database changed
    # -----------------------------------------------------

    documents = current_documents

    metadatas = current_metadatas

    ids = current_ids

    # -----------------------------------------------------
    # Rebuild BM25
    # -----------------------------------------------------

    if documents:

        tokenized_documents = [
            tokenize(document)
            for document in documents
        ]

        bm25 = BM25Okapi(
            tokenized_documents
        )

    else:

        bm25 = None

    # -----------------------------------------------------
    # Save new signature
    # -----------------------------------------------------

    _index_signature = current_signature


# =========================================================
# HELPER: NORMALIZE SCORES
# =========================================================

def min_max_normalize(scores):
    """
    Normalize a list of scores to the range [0, 1].
    """

    if not scores:
        return []

    minimum = min(scores)
    maximum = max(scores)

    if maximum == minimum:

        return [
            1.0 if maximum > 0 else 0.0
            for _ in scores
        ]

    return [
        (score - minimum) / (maximum - minimum)
        for score in scores
    ]


# =========================================================
# SEMANTIC SEARCH
# =========================================================

def semantic_search(
    query,
    top_k=DEFAULT_TOP_K
):
    """
    Perform semantic similarity search using
    BGE embeddings and ChromaDB.
    """

    sync_bm25_index()

    if not documents:
        return {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[
            query_embedding
        ],
        n_results=min(
            top_k,
            len(documents)
        ),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    return results


# =========================================================
# BM25 SEARCH
# =========================================================

def bm25_search(
    query,
    top_k=DEFAULT_TOP_K
):
    """
    Perform keyword-based BM25 search.
    """

    sync_bm25_index()

    if not documents or bm25 is None:
        return []

    tokenized_query = tokenize(query)

    scores = bm25.get_scores(
        tokenized_query
    )

    ranked_indexes = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

    ranked_indexes = ranked_indexes[:top_k]

    results = []

    for index in ranked_indexes:

        results.append(
            {
                "id": ids[index],

                "document": documents[index],

                "metadata": metadatas[index],

                "score": float(
                    scores[index]
                ),
            }
        )

    return results


# =========================================================
# HYBRID SEARCH
# =========================================================

def hybrid_search(
    query,
    top_k=DEFAULT_TOP_K
):
    """
    Hybrid retrieval combining:

    1. Semantic similarity using BGE
    2. Keyword relevance using BM25

    The two scores are normalized and combined.

    The BM25 index is automatically synchronized with
    ChromaDB so newly uploaded documents are immediately
    searchable.
    """

    # -----------------------------------------------------
    # STEP 0: SYNCHRONIZE RETRIEVAL STATE
    # -----------------------------------------------------

    sync_bm25_index()

    if not documents:

        return []


    # -----------------------------------------------------
    # STEP 1: DETERMINE CANDIDATE SIZE
    # -----------------------------------------------------

    candidate_k = min(
        RETRIEVAL_CANDIDATES,
        len(documents)
    )


    # -----------------------------------------------------
    # STEP 2: SEMANTIC RETRIEVAL
    # -----------------------------------------------------

    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    semantic_results = collection.query(
        query_embeddings=[
            query_embedding
        ],
        n_results=candidate_k,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )


    semantic_ids = semantic_results["ids"][0]

    semantic_distances = (
        semantic_results["distances"][0]
    )


    # -----------------------------------------------------
    # STEP 3: CONVERT SEMANTIC DISTANCE TO SCORE
    # -----------------------------------------------------

    semantic_raw_scores = [
        1 / (1 + distance)
        for distance in semantic_distances
    ]

    semantic_normalized = min_max_normalize(
        semantic_raw_scores
    )

    semantic_scores = {
        document_id: score
        for document_id, score
        in zip(
            semantic_ids,
            semantic_normalized
        )
    }


    # -----------------------------------------------------
    # STEP 4: BM25 RETRIEVAL
    # -----------------------------------------------------

    tokenized_query = tokenize(query)

    if bm25 is not None:

        bm25_raw_scores = bm25.get_scores(
            tokenized_query
        )

    else:

        bm25_raw_scores = [
            0.0
            for _ in documents
        ]


    bm25_normalized = min_max_normalize(
        list(bm25_raw_scores)
    )

    bm25_scores = {
        ids[index]: bm25_normalized[index]
        for index in range(len(ids))
    }


    # -----------------------------------------------------
    # STEP 5: CREATE CANDIDATE SET
    # -----------------------------------------------------

    candidate_ids = set(
        semantic_ids
    )


    bm25_ranked_indexes = sorted(
        range(len(bm25_raw_scores)),
        key=lambda i: bm25_raw_scores[i],
        reverse=True,
    )[:candidate_k]


    for index in bm25_ranked_indexes:

        candidate_ids.add(
            ids[index]
        )


    # -----------------------------------------------------
    # STEP 6: CREATE CURRENT DOCUMENT LOOKUP
    # -----------------------------------------------------

    document_lookup = {
        ids[index]: index
        for index in range(len(ids))
    }


    # -----------------------------------------------------
    # SAFETY CHECK
    # -----------------------------------------------------

    # This should never fail because both semantic retrieval
    # and BM25 now use the same synchronized ChromaDB state.
    #
    # However, keeping this check makes the system resilient
    # against an unexpected database change during retrieval.

    candidate_ids = {
        document_id
        for document_id in candidate_ids
        if document_id in document_lookup
    }


    # -----------------------------------------------------
    # STEP 7: COMBINE SCORES
    # -----------------------------------------------------

    hybrid_results = []


    for document_id in candidate_ids:

        semantic_score = semantic_scores.get(
            document_id,
            0.0
        )

        bm25_score = bm25_scores.get(
            document_id,
            0.0
        )


        final_score = (
            SEMANTIC_WEIGHT * semantic_score
            + BM25_WEIGHT * bm25_score
        )


        index = document_lookup[
            document_id
        ]


        hybrid_results.append(
            {
                "id": document_id,

                "document": documents[index],

                "metadata": metadatas[index],

                "semantic_score": round(
                    semantic_score,
                    4
                ),

                "bm25_score": round(
                    bm25_score,
                    4
                ),

                "final_score": round(
                    final_score,
                    4
                ),
            }
        )


    # -----------------------------------------------------
    # STEP 8: SORT
    # -----------------------------------------------------

    hybrid_results.sort(
        key=lambda x: x["final_score"],
        reverse=True
    )


    # -----------------------------------------------------
    # STEP 9: REMOVE DUPLICATE DOCUMENT CONTENT
    # -----------------------------------------------------

    unique_results = []

    seen_documents = set()


    for result in hybrid_results:

        document_text = result[
            "document"
        ].strip()


        if document_text in seen_documents:
            continue


        seen_documents.add(
            document_text
        )


        unique_results.append(
            result
        )


        if len(unique_results) >= top_k:
            break


    return unique_results