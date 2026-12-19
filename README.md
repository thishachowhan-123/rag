
# Ask Your Documents: RAG Document Q&A with LangChain, FAISS and Google Gemini

Upload PDF or TXT files, then chat with them. Answers come **only** from your
documents and always show the file name and page number they were found on.

## Project structure

```text
rag-document-qa/
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── .streamlit/
│   └── config.toml
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── llm.py              # Google Gemini
│   ├── rag_pipeline.py
│   └── utils.py
└── data/
    ├── uploads/
    └── faiss_index/
```

## How it works

1. **Upload:** PDF/TXT files are saved to `data/uploads/`.
2. **Extract:** Text is read page by page. TXT files get virtual pages of approximately 3,000 characters.
3. **Split:** Text is split into 1,000-character chunks with 200-character overlap.
4. **Embed:** HuggingFace converts chunks into vectors locally.
5. **Store:** Vectors go into a FAISS index.
6. **Retrieve:** The 4 most similar chunks are fetched for your question.
7. **Answer:** Google Gemini receives the retrieved chunks and strict instructions.
8. **Cite:** File name, page number and an excerpt are shown under each answer.
9. **No answer:** The app replies exactly: "The answer is not available in the uploaded document."

## Installation

**Requirements:** Python 3.10 or newer and a Google Gemini API key.

Create your API key at:
https://aistudio.google.com/apikey

### 1. Open the project folder

```bash
cd rag-document-qa
```

### 2. Create a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first installation is large because PyTorch is included with sentence-transformers.

### 4. Add your API key

Create a `.env` file in the project root and add:

```env
GOOGLE_API_KEY=your_google_api_key_here
GOOGLE_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Replace the placeholder with your own Google API key. Keep this key private.

You can also paste the API key into the app's sidebar if supported by the app.

## Run the app

```bash
streamlit run app.py
```

Your browser opens at:

http://localhost:8501

1. Upload one or more PDF/TXT files in the sidebar.
2. Select **Process documents** and wait for "Documents are ready".
3. Ask questions in the chat box.

The first run downloads the embedding model. After that, document processing and retrieval run locally, while answering questions requires an internet connection to Google Gemini.

## Customising

| What | Where |
|---|---|
| Gemini model | `GOOGLE_MODEL` in `.env` |
| Google API key | `GOOGLE_API_KEY` in `.env` |
| Embedding model | `EMBEDDING_MODEL` in `.env` |
| Chunk size / overlap / passages retrieved | `config.py` and sidebar settings |
| Answer rules | `ANSWER_PROMPT` in `src/rag_pipeline.py` |

## Troubleshooting

- **No readable text found:** The PDF may contain scanned images. Run OCR first.
- **Google API key is missing:** Check that `.env` is in the project root.
- **Authentication errors:** Verify your Google API key.
- **Model-not-found errors:** Check that the configured Gemini model is available to your API key.
- **FAISS installation fails:** Use Python 3.10–3.12 and upgrade pip.
- **Start over:** Select **Remove all** in the sidebar.
