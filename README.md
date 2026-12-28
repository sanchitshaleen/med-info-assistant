---
title: Med Info Assistant
emoji: 💊
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.32.0"
app_file: app.py
pinned: false
short_description: Label-grounded medical information responses with citations
---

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
| Generation | Groq API — `llama-3.3-70b-versatile` (free tier) |
| Guardrails | 5 pure functions — no LLM required |

## Running locally

```bash
# Install dependencies
pip install -r requirements.txt
pip install sqlite-vec

# Set generation backend (or start Ollama locally)
export GROQ_API_KEY=gsk_...

# Launch
streamlit run app.py
```

## Deploying to HF Spaces

Set `GROQ_API_KEY` in **Settings → Variables and Secrets** of your Space.
The app falls back to demo mode (golden Q&A set) when no key is present.

---

*For authorized Medical Affairs use only. Answers are grounded in approved US labeling and are not a substitute for professional clinical judgment.*
