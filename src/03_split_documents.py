from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Find project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def load_pdfs():

    all_pages = []

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found.")
        return all_pages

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


if __name__ == "__main__":

    # Step 1: Load PDF documents
    documents = load_pdfs()

    print("\nTotal pages:", len(documents))

    # Step 2: Split documents into chunks
    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    # Step 3: Display first chunk
    if chunks:

        print("\nFirst chunk content:")
        print(chunks[0].page_content[:500])

        print("\nFirst chunk metadata:")
        print(chunks[0].metadata)

        print("\nFirst chunk character count:")
        print(len(chunks[0].page_content))