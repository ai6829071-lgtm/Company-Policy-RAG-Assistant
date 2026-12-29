# Route Academy | Simple RAG with OpenAI GPT-4o mini

A beginner-friendly PDF question-answering project using LangChain, local
Hugging Face embeddings, FAISS and the OpenAI API. It uses one
fictional HR policy PDF. Includes a simple Streamlit chat app and an optional terminal app. No agents, Docker, or database server.

## Files

- `src/document_loader.py` — load the PDF and split text into chunks.
- `src/vector_store.py` — create embeddings, the FAISS store and a retriever.
- `src/rag.py` — build the prompt, connect to OpenAI, retrieve text and generate answers.
- `app.py` — simple Streamlit chat interface.
- `main.py` — connect the components and run the terminal application.
- `data/company_policy.pdf` — fictional four-page HR policy.
- `.env.example` — API key and model configuration template.
- `requirements.txt` — Python dependencies.

## Run in VS Code (Windows PowerShell)

Use 64-bit Python 3.11 or 3.12. Extract the ZIP and open the project folder in VS Code.
Open a terminal in that folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Get an API key from https://platform.openai.com/api-keys and open `.env`:

```dotenv
OPENAI_API_KEY=your_real_api_key
OPENAI_MODEL=gpt-4o-mini
```

Replace the placeholder with your real key. Never commit `.env` or share your key.
The model ID is configurable. If you get a model-not-found error, choose an
available model from the OpenAI platform for your account and update `.env`.
Ensure your OpenAI API account has access to the selected model and sufficient API quota. Quota, pricing and access depend on your account. See https://platform.openai.com/docs/models
and https://openai.com/api/pricing/.

Run the Streamlit app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

To use the terminal app instead, run `.\.venv\Scripts\python.exe main.py`.

## Run in VS Code (macOS/Linux)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with your OpenAI API key, then run:

```bash
.venv/bin/python -m streamlit run app.py
```

For the terminal app, run `.venv/bin/python main.py`.

Select `.venv` as the Python interpreter in VS Code if you use the Run button.
The first run downloads all-MiniLM-L6-v2 from Hugging Face. Internet access is
required for dependencies, the first model download and OpenAI API requests.
Embeddings run locally. The retrieved passages and questions are sent to OpenAI;
use the fictional sample or other data you are authorized to send.

## Pipeline

Indexing (once per Streamlit session or terminal program run):

PDF -> PyPDFLoader -> RecursiveCharacterTextSplitter -> HuggingFaceEmbeddings -> FAISS

Question time:

Question -> Retriever (Top-3) -> Context + page metadata -> Prompt -> OpenAI -> Answer

The FAISS index stays in memory. A new Streamlit session or terminal program run rebuilds it. Read the printed
retrieved context before evaluating the answer. The source page is one-based in
the prompt (PyPDFLoader metadata uses zero-based page indices).

## Try these questions

| Question | Expected evidence |
| --- | --- |
| How many annual leave days do employees receive? | 21 days, page 4 |
| How many unused days can employees carry forward? | 5 days, page 4 |
| What is the remote work policy? | Up to two days per week, manager approval, page 3 |
| What is the stock option vesting schedule? | Not stated in the PDF |

Type `exit` to quit the terminal app. The Streamlit app displays chat history, but each question is independent: previous messages are not sent to the model.
The prompt requests abstention and citations but cannot guarantee factual accuracy.

## Teaching order

Read `src/document_loader.py`, then `src/vector_store.py`, then `src/rag.py`, and finally `app.py` (or `main.py`).
The code is intentionally short and modular. No advanced indexing or reranking.

Reference: https://docs.langchain.com/oss/python/integrations/chat/openai

## Validation

Python syntax and provider configuration were checked for this version. The chain and retrieval wiring were smoke-tested with mocked components. The original PDF is unchanged. A live model download,
FAISS retrieval and OpenAI API execution require installing the dependencies
and supplying your own key; they were not verified against the live service here.
