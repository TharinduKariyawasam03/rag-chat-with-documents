
import os

from langchain_core.messages import HumanMessage, AIMessage

from prompts import condense_prompt, answer_prompt


class RAGChat:

    def __init__(self, retriever, model):

        self.retriever = retriever
        self.history = []

        # Create question condensation chain
        self.condense_chain = condense_prompt | model

        # Create answer generation chain
        self.answer_chain = answer_prompt | model


    def chat(self, question):

        # 1. Condense follow-up question
        if self.history:

            standalone_question = self.condense_chain.invoke({
                "history": self.history,
                "question": question
            }).text.strip()

        else:
            standalone_question = question

        # 2. Retrieve relevant documents
        docs = self.retriever.invoke(standalone_question)

        # 3. Build context
        context = "\n\n".join(
            f"[{os.path.basename(doc.metadata['source'])} "
            f"p.{doc.metadata['page'] + 1}] "
            f"{doc.page_content}"
            for doc in docs
        )

        # 4. Generate answer
        response = self.answer_chain.invoke({
            "context": context,
            "history": self.history,
            "question": question
        })

        reply = response.text.strip()

        # 5. Update conversation history
        self.history.extend([
            HumanMessage(content=question),
            AIMessage(content=reply)
        ])

        # 6. Extract source references
        sources = sorted({
            (
                os.path.basename(doc.metadata["source"]),
                doc.metadata["page"] + 1
            )
            for doc in docs
        })

        # Hide sources if the model declines to answer
        if "cannot find" in reply.lower():
            sources = []

        return reply, sources
