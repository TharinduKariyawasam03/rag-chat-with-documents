from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def load_pdfs():

    all_pages = []

    pdf_files = list(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in the data folder.")
        return all_pages

    for pdf_file in pdf_files:

        print(f"\nLoading: {pdf_file.name}")

        loader = PyPDFLoader(str(pdf_file))
        pages = loader.load()

        all_pages.extend(pages)

        print(f"Pages loaded: {len(pages)}")

    return all_pages


if __name__ == "__main__":

    documents = load_pdfs()

    print("\nTotal pages loaded:", len(documents))

    if documents:
        print("\nFirst page preview:")
        print(documents[0].page_content[:500])

        print("\nMetadata:")
        print(documents[0].metadata)