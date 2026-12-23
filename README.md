# EmbeddingGemma 2 Dimension Lab

A local Streamlit app to compare EmbeddingGemma 2 text retrieval at 128, 256, 512 and 768 dimensions.

## Features
- Built-in multi-topic sample corpus (12 topics)
- Upload TXT, MD, PDF or DOCX
- Paragraph/sentence-aware chunking with overlap
- Select one dimension and build a local index
- Search with sample or custom queries
- Build all four indexes and run a labelled topic-retrieval benchmark
- Save vectors and chunk metadata locally under `local_indexes/embeddinggemma2/`

## Install and run

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The first run downloads `google/embeddinggemma-2`. If Hugging Face requires access approval or authentication for your account, accept the model terms and authenticate with `hf auth login`.

## Important RAM notes
- This app performs **text-only** embedding and disables unused image/audio encoders.
- It runs inference on CPU and uses small batches by default.
- 2 GB RAM is still tight: model loading, PyTorch, Streamlit and document parsing all consume memory. Start with batch size 1 or 2 and modest chunk sizes. A 2 GB host is not guaranteed to run reliably.
- Do not load all four indexes into RAM simultaneously; the app memory-maps vector files and loads one dimension for search.
- The app's built-in benchmark uses a compact sample corpus. Large user documents may need more memory and time.
- The app does not parse images, audio or video embedded in PPTX. It benchmarks text retrieval only.

## Benchmark interpretation
- Hit@5: proportion of labelled sample queries where a chunk from the expected topic appears in top 5.
- MRR@5: average reciprocal rank of the first chunk from the expected topic, with zero if none appears.
- Average query time includes query embedding and vector dot-product search, but not model loading.
- Use the same chunk settings for every dimension. For fairer tests, do not change chunk size or overlap between runs.
- The sample query labels are known topic labels. They are not a substitute for a manually labelled evaluation set from your own PPTs.

## Local persistence and privacy
Indexes are written to `local_indexes/embeddinggemma2/<dimension>d/` as:
- `vectors.npy`
- `chunks.json`

These files persist on the machine's local filesystem. Streamlit Session State is used only for transient UI state; it resets when the browser session ends. On ephemeral hosting, local files may be deleted when the instance restarts. Keep sensitive files private and secure the host.
