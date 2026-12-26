
from langchain_core.prompts import ChatPromptTemplate


# Question condensation prompt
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


# Answer generation prompt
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
