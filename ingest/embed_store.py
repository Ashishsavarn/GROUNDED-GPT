import chromadb
from sentence_transformers import SentenceTransformer

from ingest.loader import load_pdf
from ingest.chunker import chunk_documents


# =========================================================
# CONFIGURATION
# =========================================================

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CHROMA_PATH = "chroma_db"

COLLECTION_NAME = "groundedgpt"


# =========================================================
# EMBEDDING MODEL
# =========================================================

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)


# =========================================================
# CHROMA CLIENT
# =========================================================

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# =========================================================
# REMOVE EXISTING DOCUMENT
# =========================================================

def remove_existing_document(filename):
    """
    Remove all chunks belonging to a document with
    the same filename.

    This prevents duplicate indexing when a user
    uploads the same PDF again.
    """

    filename = filename.lower()

    stored_data = collection.get(
        include=[
            "metadatas",
        ]
    )

    ids = stored_data.get(
        "ids",
        []
    )

    metadatas = stored_data.get(
        "metadatas",
        []
    )

    ids_to_delete = []

    for document_id, metadata in zip(
        ids,
        metadatas
    ):

        source = str(
            metadata.get(
                "source",
                ""
            )
        )

        source_filename = (
            source.replace("\\", "/")
            .split("/")[-1]
            .lower()
        )

        if source_filename == filename:

            ids_to_delete.append(
                document_id
            )

    if ids_to_delete:

        collection.delete(
            ids=ids_to_delete
        )

        print(
            f"Removed {len(ids_to_delete)} "
            f"existing chunks for {filename}"
        )


# =========================================================
# CREATE VECTOR STORE
# =========================================================

def create_vector_store(pdf_path):
    """
    Load a PDF, split it into chunks, generate embeddings,
    and store the chunks in ChromaDB.

    If a document with the same filename already exists,
    its old chunks are removed first.
    """

    # -----------------------------------------------------
    # DOCUMENT FILENAME
    # -----------------------------------------------------

    filename = (
        str(pdf_path)
        .replace("\\", "/")
        .split("/")[-1]
    )


    # -----------------------------------------------------
    # REMOVE OLD VERSION
    # -----------------------------------------------------

    remove_existing_document(
        filename
    )


    # -----------------------------------------------------
    # LOAD PDF
    # -----------------------------------------------------

    documents = load_pdf(
        pdf_path
    )


    # -----------------------------------------------------
    # CHUNK PDF
    # -----------------------------------------------------

    chunks = chunk_documents(
        documents
    )


    if not chunks:

        raise ValueError(
            "No text could be extracted from the document."
        )


    # -----------------------------------------------------
    # PREPARE STORAGE
    # -----------------------------------------------------

    ids = []

    texts = []

    embeddings = []

    metadatas = []


    # -----------------------------------------------------
    # CREATE EMBEDDINGS
    # -----------------------------------------------------

    for i, chunk in enumerate(chunks):

        source = chunk.metadata.get(
            "source",
            pdf_path
        )

        page = chunk.metadata.get(
            "page",
            0
        )


        # -------------------------------------------------
        # UNIQUE CHUNK ID
        # -------------------------------------------------

        chunk_id = (
            f"{source}_page_{page}_chunk_{i}"
        )


        ids.append(
            chunk_id
        )


        # -------------------------------------------------
        # TEXT
        # -------------------------------------------------

        texts.append(
            chunk.page_content
        )


        # -------------------------------------------------
        # EMBEDDING
        # -------------------------------------------------

        vector = embedding_model.encode(
            chunk.page_content,
            normalize_embeddings=True
        ).tolist()


        embeddings.append(
            vector
        )


        # -------------------------------------------------
        # METADATA
        # -------------------------------------------------

        metadata = dict(
            chunk.metadata
        )

        metadata["source"] = source

        metadata["page"] = page

        metadata["filename"] = filename


        metadatas.append(
            metadata
        )


    # -----------------------------------------------------
    # STORE IN CHROMADB
    # -----------------------------------------------------

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )


    print(
        f"Indexed {len(chunks)} chunks "
        f"from {filename}"
    )


    return collection