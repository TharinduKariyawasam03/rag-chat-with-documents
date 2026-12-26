# IT3091 AI Lecture Assistant – Conversational RAG

A conversational AI application that allows students to ask questions about their IT3091 Machine Learning lecture PDFs. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from lecture documents and generate answers with source references.

## Features

- Load multiple PDF lecture documents.
- Split documents into smaller text chunks.
- Generate embeddings using Google Gemini.
- Store and retrieve embeddings using FAISS.
- Save and reload the vector database.
- Ask questions using natural language.
- Support follow-up questions using conversation history.
- Retrieve relevant lecture content before generating answers.
- Display source lecture files and page references.
- Handle questions that cannot be answered from the documents.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | RAG application framework |
| Groq | LLM for answer generation |
| Google Gemini Embeddings | Text embedding generation |
| FAISS | Vector storage and similarity search |
| PyPDF | PDF document loading |
| uv | Python package and environment management |

## Project Architecture

The application follows a conversational RAG architecture:

1. **Document Loading:** Load PDF lecture notes.
2. **Text Splitting:** Divide documents into smaller chunks.
3. **Embedding Generation:** Convert text chunks into numerical vectors.
4. **Vector Storage:** Store embeddings in a FAISS index.
5. **Retrieval:** Retrieve relevant chunks based on the user's question.
6. **Question Condensation:** Convert follow-up questions into standalone questions using conversation history.
7. **Answer Generation:** Generate answers using retrieved lecture content.
8. **Source References:** Return the relevant lecture documents and page numbers.

## Project Structure

```text
rag-chat-with-documents/
│
├── data/
│   ├── Lecture 1.pdf
│   ├── Lecture 2.pdf
│   ├── ...
│   └── Lecture 10.pdf
│
├── src/
│   ├── __init__.py
│   ├── 02_download_and_load_pdfs.py
│   ├── 03_split_documents.py
│   ├── 04_generate_embeddings.py
│   ├── 05_create_faiss_store.py
│   ├── 06_load_faiss_store.py
│   ├── 08_rag_answer.py
│   ├── 09_question_condensation.py
│   ├── 10_conversational_rag.py
│   ├── vectorstore.py
│   ├── prompts.py
│   ├── chat.py
│   └── app.py
│
├── .env
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-chat-with-documents.git
cd rag-chat-with-documents
```

### 2. Install dependencies

Install the project dependencies using uv:

```bash
uv sync
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
```

Do not upload your `.env` file to GitHub.

### 4. Add lecture documents

Place your PDF lecture documents inside the `data/` folder.

### 5. Build the FAISS vector database

```bash
uv run python "src/05_create_faiss_store.py"
```

This process loads the PDF documents, splits them into chunks, generates embeddings, and creates the FAISS vector database.

### 6. Run the application

```bash
uv run python "src/app.py"
```

## Example Usage

**User:**
What is dimensionality reduction?

**AI Assistant:**
Dimensionality reduction is the process of reducing the number of features in a dataset while preserving important information.

**Sources:**
- Lecture 9 – Page 3
- Lecture 4 – Page 12

You can also ask follow-up questions without repeating the earlier context.

## Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key for the Groq language model |
| `GOOGLE_API_KEY` | API key for Google Gemini embeddings |

## Important Notes

- The FAISS vector database is stored locally.
- The application uses conversation history during a chat session.
- Conversation history is stored in memory and is not permanently saved.
- If lecture PDFs are changed, rebuild the vector database.
- Only load FAISS index files that you created or trust.

## Future Improvements

- Streamlit or React-based user interface.
- Support for uploading PDFs directly.
- Persistent conversation history.
- Hybrid search and reranking.
- Improved retrieval evaluation.
- Support for additional document formats.

## Author

**Tharindu Kariyawasam**

Data Science Undergraduate  
Sri Lanka Institute of Information Technology (SLIIT)

GitHub: https://github.com/TharinduKariyawasam03