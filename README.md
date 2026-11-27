
# AI-Powered PDF Chatbot using RAG
url:https://aw3kfkz2juaegspbtmbvtx.streamlit.app/

## Project Overview
An AI-powered chatbot that allows users to upload PDF documents and ask questions about their content.

## Technologies Used
- Python
- Streamlit
- Google Gemini API
- Retrieval-Augmented Generation (RAG)
- Sentence Transformers
- FAISS
- PyMuPDF
- NumPy

## Key Features
- Multiple PDF uploads
- PDF text extraction
- Text chunking
- Semantic embeddings
- FAISS vector search
- Context-based AI answers
- Source PDF and page references

## Architecture
PDF Upload
    ↓
Text Extraction
    ↓
Text Chunking
    ↓
Embedding Generation
    ↓
FAISS Vector Database
    ↓
Relevant Context Retrieval
    ↓
Gemini LLM
    ↓
Final Answer

## How to Run

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies.
4. Add your Gemini API key to `.env`.
5. Run the Streamlit application.

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```
