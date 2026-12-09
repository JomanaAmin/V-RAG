# Local RAG service

This service runs retrieval locally with the saved BGE-M3 vectors and sends the
retrieved excerpts to Qwen through LM Studio's local API. The launcher uses
LM Studio's CLI headlessly; it does not require the GUI to stay open or call a
hosted LLM API.

## Setup

1. Install LM Studio and run it once to initialize it. The launcher uses its
   bundled `lms` command and headless daemon; you do not need to keep the GUI
   open.
2. The default GGUF path is
   `RAG\Qwen3.5-9B-abliterated-Q4_K_M\Qwen3.5-9B-abliterated-Q4_K_M.gguf`.
   The launcher registers it with `lms import` using a hard link, so it does
   not duplicate the 5.6 GB file. The script only imports it if its
   `LMS_MODEL_REPO` entry is not already registered.
   The project and LM Studio model directory are both on `D:` here, which
   allows a hard link. If you move either to another volume, use a symbolic
   link (Windows Developer Mode or administrator privileges may be required).
3. From this directory, create an environment and install the RAG dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

## Launch

Use that same environment's Python to launch:

```powershell
.\.venv\Scripts\python.exe run_local.py
```

The launcher starts the LM Studio daemon and local server if needed, checks
free NVIDIA VRAM with `nvidia-smi`, asks `lms load --estimate-only` about GPU
offload ratios in 5% increments, and loads the highest ratio that fits while
reserving 1.5 GiB. It uses an 8,192-token context by default. If a matching
model is already loaded, it reuses that instance without changing its settings.

The BGE-M3 query embedder runs on CPU by default so it does not compete with
Qwen for GPU memory. Increase `LMS_GPU_RESERVE_GIB` if another component such
as future ASR will need more GPU memory.

Open `http://127.0.0.1:8000/docs` to test `POST /query`. For example:

```json
{
  "query": "What can help a person with dementia who keeps misplacing things?",
  "top_k": 5
}
```

`POST /query` accepts text, retrieves chunks, calls the local LM Studio chat
completion endpoint, and returns both the answer and retrieved source metadata.
An ASR component can later submit its transcript as the `query` field without
changing the RAG service. On first use,
`sentence-transformers` may need to download the BGE-M3 query encoder; after
its model files are cached, the service can run offline.

## Settings

- `RAG_MODEL_PATH`: GGUF path (defaults to the Qwen file in the repo).
- `LMS_MODEL_REPO`: LM Studio model key used for the hard-link import (default
  `v-rag/qwen3.5-9b-abliterated`).
- `LMS_CONTEXT_LENGTH`: model context length (default `8192`).
- `LMS_GPU_RESERVE_GIB`: VRAM kept free during automatic offload selection
  (default `1.5`).
- `LMS_GPU_OFFLOAD`: optional explicit GPU ratio from `0` to `1`; otherwise the
  launcher selects a fitting ratio from free VRAM.
- `LMS_GPU_INDEX`: NVIDIA GPU index to inspect (default `0`).
- `LM_STUDIO_HOST` / `LM_STUDIO_PORT`: local server address (defaults to
  `127.0.0.1:1234`).
- `RAG_HOST` / `RAG_PORT`: RAG API bind address (defaults to `127.0.0.1:8000`).
- `RAG_LLM_TIMEOUT`: generation timeout in seconds (default `120`).
- `RAG_EMBEDDING_MODEL`: query embedding model (default `BAAI/bge-m3`).
- `RAG_EMBEDDING_DEVICE`: embedding device (default `cpu`).

The saved vectors and query encoder must use the same embedding model. When
stopping the RAG API with Ctrl+C, the LM Studio daemon and loaded model remain
available; run `lms unload v-rag-qwen` if you want to free VRAM.
