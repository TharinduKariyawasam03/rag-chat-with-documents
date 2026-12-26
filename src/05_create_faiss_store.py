
from pathlib import Path
import os
import pickle
import time

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
CACHE_FILE = BASE_DIR / "embedding_cache.pkl"
INDEX_DIR = BASE_DIR / "paper_index"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 5
BATCH_DELAY = 15
RETRY_DELAY = 60


# ==================================================
# 2. LOAD PDF DOCUMENTS
# ==================================================

def load_pdfs():

    all_pages = []

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {DATA_DIR}"
        )

    for pdf_file in pdf_files:

        print(f"\nLoading: {pdf_file.name}")

        loader = PyPDFLoader(str(pdf_file))

        pages = loader.load()

        all_pages.extend(pages)

        print(f"Pages loaded: {len(pages)}")

    return all_pages


# ==================================================
# 3. SPLIT DOCUMENTS INTO CHUNKS
# ==================================================

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


# ==================================================
# 4. LOAD SAVED EMBEDDING CACHE
# ==================================================

def load_embedding_cache():

    if CACHE_FILE.exists():

        print("\nLoading saved embedding cache...")

        with open(CACHE_FILE, "rb") as file:

            cached_data = pickle.load(file)

        print(
            f"Cached embeddings found: {len(cached_data)}"
        )

        return cached_data

    return []


# ==================================================
# 5. GENERATE AND CACHE EMBEDDINGS
# ==================================================

def generate_and_cache_embeddings(chunks, embedding_model):

    cached_data = load_embedding_cache()

    # Check whether all chunks are already embedded
    if len(cached_data) > len(chunks):

        raise ValueError(
            "Cache contains more embeddings than current chunks. "
            "Delete embedding_cache.pkl and rebuild."
        )

    if len(cached_data) == len(chunks):

        print("\nAll embeddings already available in cache.")

        return cached_data

    total_batches = (
        len(chunks) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    # Resume from the next unprocessed chunk
    for start in range(
        len(cached_data),
        len(chunks),
        BATCH_SIZE
    ):

        batch = chunks[start:start + BATCH_SIZE]

        batch_number = start // BATCH_SIZE + 1

        print(
            f"\nGenerating batch {batch_number}/{total_batches}"
        )

        while True:

            try:

                texts = [
                    chunk.page_content
                    for chunk in batch
                ]

                batch_vectors = embedding_model.embed_documents(
                    texts
                )

                # Store text, vector and metadata
                for chunk, vector in zip(batch, batch_vectors):

                    cached_data.append({
                        "text": chunk.page_content,
                        "vector": vector,
                        "metadata": chunk.metadata
                    })

                # Save after every successful batch
                with open(CACHE_FILE, "wb") as file:

                    pickle.dump(cached_data, file)

                print(
                    f"Saved {len(cached_data)}/{len(chunks)} embeddings."
                )

                break

            except Exception as error:

                error_message = str(error)

                if (
                    "429" in error_message
                    or "RESOURCE_EXHAUSTED" in error_message
                ):

                    print(
                        f"Rate limit reached. "
                        f"Waiting {RETRY_DELAY} seconds..."
                    )

                    time.sleep(RETRY_DELAY)

                else:

                    raise

        # Wait before sending the next batch
        if start + BATCH_SIZE < len(chunks):

            time.sleep(BATCH_DELAY)

    return cached_data


# ==================================================
# 6. CREATE FAISS VECTOR STORE
# ==================================================

def create_faiss_store(cached_data, embedding_model):

    print("\nCreating FAISS vector store...")

    # Pair each text with its existing embedding
    text_embeddings = [
        (item["text"], item["vector"])
        for item in cached_data
    ]

    # Collect original metadata
    metadatas = [
        item["metadata"]
        for item in cached_data
    ]

    # Create FAISS using existing embeddings
    vector_store = FAISS.from_embeddings(
        text_embeddings,
        embedding_model,
        metadatas=metadatas
    )

    # Save FAISS index locally
    vector_store.save_local(str(INDEX_DIR))

    print("\nFAISS index saved successfully!")

    return vector_store


# ==================================================
# 7. TEST SIMILARITY SEARCH
# ==================================================

def test_similarity_search(vector_store):

    question = "What is dimensionality reduction?"

    print("\nSearch question:", question)

    results = vector_store.similarity_search(
        question,
        k=3
    )

    print("\nTop 3 relevant document chunks:")

    for i, document in enumerate(results, start=1):

        print(f"\nResult {i}:")

        print(document.page_content[:300])

        print("\nMetadata:")

        print(document.metadata)


# ==================================================
# 8. MAIN PROGRAM
# ==================================================

if __name__ == "__main__":

    # Check Google API key
    if not os.getenv("GOOGLE_API_KEY"):

        raise ValueError(
            "GOOGLE_API_KEY was not found in .env"
        )

    # Initialize embedding model
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

    # Step 1: Load PDFs
    documents = load_pdfs()

    print("\nTotal pages:", len(documents))

    # Step 2: Split documents
    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    # Step 3: Generate or reuse embeddings
    cached_data = generate_and_cache_embeddings(
        chunks,
        embedding_model
    )

    print(
        "\nTotal cached embeddings:",
        len(cached_data)
    )

    # Step 4: Create FAISS vector store
    vector_store = create_faiss_store(
        cached_data,
        embedding_model
    )

    # Step 5: Test similarity search
    test_similarity_search(vector_store)

    print("\nProject indexing completed successfully!")
