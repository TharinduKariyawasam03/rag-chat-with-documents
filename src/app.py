
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from langchain.chat_models import init_chat_model

from vectorstore import load_retriever
from chat import RAGChat


def main():

    print("=" * 60)
    print("IT3091 AI LECTURE ASSISTANT")
    print("=" * 60)

    try:

        # 1. Initialize Groq model
        model = init_chat_model(
            "groq:openai/gpt-oss-120b",
            temperature=0
        )

        # 2. Load document retriever
        retriever = load_retriever()

        # 3. Create RAG chatbot
        assistant = RAGChat(retriever, model)

        print("\nAssistant is ready!")
        print("Ask questions about your Machine Learning lectures.")
        print("Type 'exit' or 'quit' to stop.")

        # 4. Interactive chat loop
        while True:

            question = input("\nYou: ").strip()

            if not question:
                continue

            if question.lower() in ["exit", "quit"]:
                print("\nGoodbye!")
                break

            try:

                # Generate answer
                reply, sources = assistant.chat(question)

                print("\nAI:", reply)

                # Display sources
                print("\nSources:")

                if sources:
                    for filename, page in sources:
                        print(f"- {filename}, Page {page}")
                else:
                    print("No supporting sources displayed.")

            except Exception as e:
                print("\nCould not process your question.")
                print("Error:", str(e))

    except Exception as e:

        print("\nApplication could not start.")
        print("Error:", str(e))


if __name__ == "__main__":
    main()
