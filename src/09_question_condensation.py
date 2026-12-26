
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

# --------------------------------------------------
# 2. Initialize Groq model
# --------------------------------------------------

model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)

# --------------------------------------------------
# 3. Create sample conversation history
# --------------------------------------------------

history = [
    HumanMessage(
        content="What is Principal Component Analysis (PCA)?"
    ),
    AIMessage(
        content=(
            "PCA is a dimensionality reduction technique "
            "that transforms correlated features into a "
            "smaller set of uncorrelated principal components."
        )
    )
]

# --------------------------------------------------
# 4. Create question condensation prompt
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
# 5. Create condensation chain
# --------------------------------------------------

condense_chain = condense_prompt | model

# --------------------------------------------------
# 6. Ask a follow-up question
# --------------------------------------------------

question = "Why do we use it?"

# --------------------------------------------------
# 7. Generate standalone question
# --------------------------------------------------

response = condense_chain.invoke({
    "history": history,
    "question": question 
})

standalone_question = response.text.strip()

# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("Previous conversation:")
for message in history:
    print(message.type.upper() + ":", message.content)

print("\nOriginal follow-up question:")
print(question)

print("\nStandalone question:")
print(standalone_question)
