# Chat with Multiple Documents

## Project Overview
Chat with Multiple Documents is an AI-powered application that allows users to upload multiple PDF files and interact with them using natural language queries. The system processes the documents, converts them into embeddings, and uses a vector database (FAISS) to retrieve relevant context and generate accurate responses.

---

## Features
- Upload multiple PDF documents
- Extract and process text from PDFs
- Split documents into chunks for efficient processing
- Generate embeddings for semantic search
- Fast similarity search using FAISS index
- Ask questions based on uploaded documents
- AI-generated responses based on relevant context

---

## Tech Stack
- Python
- Streamlit
- LangChain
- FAISS (Vector Database)
- PyPDF2 or similar PDF processing library
- OpenAI / Gemini API (if used)
- HuggingFace Embeddings (optional)

---

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/Sathvikarai/Chat_with_Multiple_Document.git
cd Chat_with_Multiple_Document
