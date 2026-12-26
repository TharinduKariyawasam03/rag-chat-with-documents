from pathlib import Path
import os

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

import time

# Load environment variables
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"


def load_pdfs():

    all_pages = []

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError("No PDF files found in data folder.")

    for pdf_file in pdf_files:

        print(f"Loading: {pdf_file.name}")

        loader = PyPDFLoader(str(pdf_file))
        pages = loader.load()

        all_pages.extend(pages)

        print(f"Pages loaded: {len(pages)}")

    return all_pages


def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


def generate_embeddings(chunks):

    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY was not found in .env")

    embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

    vectors = []

    batch_size = 5
    delay = 15

    total_batches = (len(chunks) + batch_size - 1) // batch_size

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        batch_number = start // batch_size + 1

        print(f"\nGenerating batch {batch_number}/{total_batches}")

        while True:
            try:
                batch_vectors = embedding_model.embed_documents(
                    [chunk.page_content for chunk in batch]
                )

                vectors.extend(batch_vectors)
                print("Batch completed successfully.")

                break

            except Exception as error:

                if "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error):

                    print("Rate limit reached. Waiting 60 seconds...")
                    time.sleep(60)

                else:
                    raise

        if start + batch_size < len(chunks):
            time.sleep(delay)

    return vectors


if __name__ == "__main__":

    # Step 1: Load PDF documents
    documents = load_pdfs()

    print("\nTotal pages:", len(documents))

    # Step 2: Split documents into chunks
    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    # Step 3: Generate embeddings
    vectors = generate_embeddings(chunks)

    print("\nTotal embedding vectors:", len(vectors))

    if vectors:

        print("\nFirst embedding vector:")
        print(vectors[0][:10])

        print("\nEmbedding dimensions:")
        print(len(vectors[0]))