
import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage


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
# 4. Load FAISS vector store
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
# 6. Initialize Groq model
# --------------------------------------------------

model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)


# --------------------------------------------------
# 7. Create question condensation prompt
# --------------------------------------------------

condense_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Rewrite the latest question as one standalone
        question that makes sense without the conversation.

        Do not answer the question.
        Return only the rewritten question.
        """
    ),
    ("placeholder", "{history}"),
    ("human", "{question}")
])


# --------------------------------------------------
# 8. Create answer prompt
# --------------------------------------------------

answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an AI lecture assistant.

        Answer using only the provided lecture context.

        If the answer is not available in the context,
        say that you cannot find it in the lecture documents.

        Keep your answer clear and easy to understand.

        Context:
        {context}
        """
    ),
    ("placeholder", "{history}"),
    ("human", "{question}")
])


# --------------------------------------------------
# 9. Create chains
# --------------------------------------------------

condense_chain = condense_prompt | model

answer_chain = answer_prompt | model


# --------------------------------------------------
# 10. Create conversation history
# --------------------------------------------------

history = []


# --------------------------------------------------
# 11. Create conversational RAG function
# --------------------------------------------------

def chat(question):

    # Condense follow-up question
    if history:
        standalone_question = condense_chain.invoke({
            "history": history,
            "question": question
        }).text.strip()
    else:
        standalone_question = question

    print("\nStandalone question:", standalone_question)

    # Retrieve relevant documents
    docs = retriever.invoke(standalone_question)

    # Build context with source information
    context = "\n\n".join(
        f"[{os.path.basename(doc.metadata['source'])} "
        f"p.{doc.metadata['page'] + 1}] "
        f"{doc.page_content}"
        for doc in docs
    )

    # Generate answer
    response = answer_chain.invoke({
        "context": context,
        "history": history,
        "question": question
    })

    reply = response.text

    # Update conversation history
    history.extend([
        HumanMessage(content=question),
        AIMessage(content=reply)
    ])

    # Collect sources
    sources = sorted({
        (
            os.path.basename(doc.metadata["source"]),
            doc.metadata["page"] + 1
        )
        for doc in docs
    })

    # Hide sources when the answer indicates
    # that the information was not found
    if "cannot find" in reply.lower():
        sources = []

    return reply, sources


# --------------------------------------------------
# 12. Interactive chat loop
# --------------------------------------------------

print("\n" + "=" * 60)
print("Welcome to IT3091 AI Lecture Assistant!")
print("Ask questions about your Machine Learning lectures.")
print("Type 'exit' or 'quit' to stop.")
print("=" * 60)

while True:

    # Get user question
    question = input("\nYou: ").strip()

    # Check empty input
    if not question:
        continue

    # Check exit command
    if question.lower() in ["exit", "quit"]:
        print("\nGoodbye! Thank you for using the assistant.")
        break

    try:

        # Generate answer and sources
        reply, sources = chat(question)

        # Display AI answer
        print("\nAI:", reply)

        # Display source references
        print("\nSources:")

        if sources:
            for filename, page in sources:
                print(f"- {filename}, Page {page}")
        else:
            print("No supporting sources displayed.")

    except Exception as e:
        print("\nAn error occurred:", str(e))


# --------------------------------------------------
# 13. Display conversation summary
# --------------------------------------------------

print("\nTotal messages in history:", len(history))