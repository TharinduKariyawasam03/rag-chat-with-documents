
import os

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS


INDEX_DIR = "paper_index"


def load_retriever():

    # Check whether the saved index exists
    if not os.path.exists(INDEX_DIR):
        raise FileNotFoundError(
            "FAISS index not found. "
            "Run 05_create_faiss_store.py first."
        )

    # Initialize embedding model
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

    # Load saved FAISS index
    store = FAISS.load_local(
        INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("FAISS index loaded successfully!")

    # Create retriever
    retriever = store.as_retriever(
        search_kwargs={"k": 3}
    )

    return retriever
