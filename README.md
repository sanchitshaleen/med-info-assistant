# Med Info Assistant

An AI assistant that drafts **cited, label-grounded answers** for Medical Affairs specialists and MSLs at pharma companies.

## What it does

- Searches the current US drug label (DailyMed SPL) for relevant sections using **hybrid retrieval** (keyword BM25 + semantic vector search, fused with RRF)
- Generates an answer grounded exclusively in retrieved label text
- Requires inline citations (`[CHUNK_ID]`) for every factual claim
- Runs **5 safety guardrails** automatically: citation integrity, verbatim safety text, numeric accuracy, off-label detection, jurisdiction consistency
- Flags potential **adverse events** for Pharmacovigilance escalation

## Drug corpus (10 drugs, DailyMed labels)

warfarin sodium · metformin hydrochloride · adalimumab · apixaban · tacrolimus · methotrexate · atorvastatin calcium · lisinopril · pembrolizumab · sildenafil citrate

## Architecture

| Layer | Technology |
|---|---|
| Corpus | DailyMed SPL XML → SQLite (177 chunks) |
| Keyword search | FTS5 BM25 (porter tokenizer) |
| Semantic search | `all-MiniLM-L6-v2` via sentence-transformers, sqlite-vec |
| Fusion | Reciprocal Rank Fusion (RRF k=60) |
| Generation | HF Inference API (Mistral-7B) or Groq (Llama-3.3-70B) — auto-detected |
| Guardrails | 5 pure functions — no LLM required |

## Running locally

```bash
# Install dependencies
pip install -r requirements.txt

# Set generation backend — either:
export HF_TOKEN=hf_...        # HuggingFace token (huggingface.co/settings/tokens)
# or
export GROQ_API_KEY=gsk_...   # Groq key (console.groq.com)
# or start Ollama locally (ollama pull mistral)

streamlit run app.py
```

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub
2. Go to share.streamlit.io → New app → select the repo → `app.py`
3. In **Advanced settings → Secrets**, add:
   ```toml
   HF_TOKEN = "hf_..."
   ```
4. Deploy — the app will show **"Live mode — HuggingFace Inference API"**

---

*For authorized Medical Affairs use only. Answers are grounded in approved US labeling and are not a substitute for professional clinical judgment.*
