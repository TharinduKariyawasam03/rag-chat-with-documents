
import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

# Define the saved index location
INDEX_DIR = "paper_index"

# Initialize the embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# Check whether the saved index exists
if not os.path.exists(INDEX_DIR):
    raise FileNotFoundError(
        "FAISS index not found. Run 05_create_faiss_store.py first."
    )

# Load the existing FAISS index
store = FAISS.load_local(
    INDEX_DIR,
    embeddings,
    allow_dangerous_deserialization=True
)

print("FAISS index loaded successfully!")

# Create a retriever
retriever = store.as_retriever(
    search_kwargs={"k": 3}
)

# Ask a question
question = "What is dimensionality reduction?"

# Retrieve relevant chunks
results = retriever.invoke(question)

# Display results
print("\nSearch question:", question)

for i, doc in enumerate(results, start=1):
    print(f"\nResult {i}:")
    print(doc.page_content[:500])

    print("\nSource:", doc.metadata["source"])
    print("Page:", doc.metadata["page"] + 1)

print("\nSearch completed successfully!")
