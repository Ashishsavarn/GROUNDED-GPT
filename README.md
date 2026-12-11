# GroundedGPT

GroundedGPT indexes PDFs and answers questions using retrieved passages. The response includes page references and the verification result.

## Run locally

Use Python 3.12 and allow disk space for PyTorch and the embedding model.

```shell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a local `.env` file with `GROQ_API_KEY` set to your Groq API key. Git ignores this file.

```shell
.venv\Scripts\python.exe -m uvicorn api.main:app
```

Open [the web workspace](http://127.0.0.1:8000/workspace), upload `data/basic-text.pdf`, and ask what the sample document was created to test. Expand a source below an answer to inspect the retrieved excerpt. The first startup downloads the embedding model.

The document list is rebuilt from the local ChromaDB index. The web workspace saves completed answers in the current browser. Use the virtual environment's Python to run `-m streamlit run app.py` for the alternate interface or `eval/run_eval.py` for the command-line evaluation against a running API.
