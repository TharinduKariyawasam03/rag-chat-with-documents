
import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

# --------------------------------------------------
# 2. Configuration
# --------------------------------------------------

INDEX_DIR = "paper_index"

# --------------------------------------------------
# 3. Initialize embedding model
# --------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# --------------------------------------------------
# 4. Load existing FAISS vector store
# --------------------------------------------------

if not os.path.exists(INDEX_DIR):
    raise FileNotFoundError(
        "FAISS index not found. Run 05_create_faiss_store.py first."
    )

store = FAISS.load_local(
    INDEX_DIR,
    embeddings,
    allow_dangerous_deserialization=True
)

print("FAISS index loaded successfully!")

# --------------------------------------------------
# 5. Create retriever
# --------------------------------------------------

retriever = store.as_retriever(
    search_kwargs={"k": 3}
)

# --------------------------------------------------
# 6. Initialize Groq LLM
# --------------------------------------------------

model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)

# --------------------------------------------------
# 7. Create answer prompt
# --------------------------------------------------

answer_prompt = ChatPromptTemplate.from_template(
    """
    You are an AI lecture assistant.

    Answer the question using only the provided context.

    If the answer is not available in the context,
    say that you cannot find the answer in the lecture documents.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
)

# --------------------------------------------------
# 8. Connect prompt and model
# --------------------------------------------------

chain = answer_prompt | model

# --------------------------------------------------
# 9. Create RAG function
# --------------------------------------------------

def ask_question(question):

    # Retrieve relevant documents
    docs = retriever.invoke(question)

    # Combine retrieved documents into context
    context = "\n\n".join(
        f"[{os.path.basename(doc.metadata['source'])} "
        f"p.{doc.metadata['page'] + 1}] "
        f"{doc.page_content}"
        for doc in docs
    )

    # Generate answer using the LLM
    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response.text


# --------------------------------------------------
# 10. Test the RAG application
# --------------------------------------------------

question = "What is dimensionality reduction?"

answer = ask_question(question)

print("\nQuestion:", question)

print("\nAI Answer:")
print(answer)

print("\nRAG application completed successfully!")
