# Med Info Assistant

An AI assistant that drafts **cited, label-grounded answers** for Medical Affairs specialists and MSLs at pharma companies.

**Live demo:** https://med-info-assistant-6tartffev7lh2xaax2g8pj.streamlit.app/

## What it does

- Searches the current US drug label (DailyMed SPL) for relevant sections using **hybrid retrieval** (keyword BM25 + semantic vector search, fused with RRF)
- Generates an answer grounded exclusively in retrieved label text
- Requires inline citations (`[CHUNK_ID]`) for every factual claim
- Runs **5 safety guardrails** automatically: citation integrity, verbatim safety text, numeric accuracy, off-label detection, jurisdiction consistency
- Flags potential **adverse events** for Pharmacovigilance escalation
- Blocks out-of-context queries (non-medical questions) via topic relevance guardrail

## Drug corpus (10 drugs, DailyMed labels)

warfarin sodium · metformin hydrochloride · adalimumab · apixaban · tacrolimus · methotrexate · atorvastatin calcium · lisinopril · pembrolizumab · sildenafil citrate

## Architecture

| Layer | Technology |
|---|---|
| Corpus | DailyMed SPL XML → SQLite (177 chunks) |
| Keyword search | FTS5 BM25 (porter tokenizer) |
| Semantic search | `all-MiniLM-L6-v2` via sentence-transformers, sqlite-vec |
| Fusion | Reciprocal Rank Fusion (RRF k=60) |
| Generation (deployed) | `qwen/qwen3.8-27b` via Groq API |
| Generation (local dev) | `qwen2.5:7b` via Ollama |
| Guardrails | 5 pure functions — no LLM required |

### Ingestion pipeline

```mermaid
flowchart LR
    A([DailyMed SPL\nXML]) --> B[XML Parser]
    B --> C[Chunker\nby section code]
    C --> D[(SQLite\nchunks +\ndocument_registry)]
    C --> E[all-MiniLM-L6-v2\nembeddings]
    E --> F[(sqlite-vec\nvector index)]
    C --> G[(FTS5\nBM25 index)]

    style A fill:#dbeafe,stroke:#3b82f6
    style D fill:#f0fdf4,stroke:#22c55e
    style F fill:#f0fdf4,stroke:#22c55e
    style G fill:#f0fdf4,stroke:#22c55e
```

### Query-time pipeline

```mermaid
flowchart TD
    Q([User query\n+ drug + jurisdiction]) --> TR{Topic relevance\nguardrail}
    TR -->|fail| RF([Refusal])
    TR -->|pass| KW[FTS5 keyword search\nBM25]
    TR -->|pass| VS[Vector search\nall-MiniLM-L6-v2]
    KW --> RRF[RRF fusion\nk=60]
    VS --> RRF
    RRF --> TK[Top 4 chunks\n≤2000 chars each]
    TK --> AE([AE screen\nbackground thread])
    TK --> PB[Prompt builder\nsystem prompt + context\n+ citation reminder]
    PB --> LLM[LLM generation\nqwen3.8-27b / qwen2.5:7b]
    LLM --> GR[5 safety guardrails\ncitations · verbatim · numbers\noff-label · jurisdiction]
    GR --> RS([Cited response])

    style Q fill:#dbeafe,stroke:#3b82f6
    style RF fill:#fee2e2,stroke:#ef4444
    style RS fill:#f0fdf4,stroke:#22c55e
    style AE fill:#fef9c3,stroke:#eab308
    style GR fill:#fef3c7,stroke:#f59e0b
```

## Running locally

```bash
# Install dependencies
pip install -r requirements.txt

# Start Ollama and pull the local model
ollama pull qwen2.5:7b

streamlit run app.py
```

The app auto-detects the available backend in this order:
1. **Groq** — if `GROQ_API_KEY` is set (fastest, recommended for cloud)
2. **HuggingFace** — if `HF_TOKEN` is set
3. **Ollama** — if reachable at `localhost:11434` (local dev default)

To use Groq locally:
```bash
export GROQ_API_KEY=gsk_...
streamlit run app.py
```

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub
2. Go to share.streamlit.io → New app → select the repo → `app.py`
3. In **Settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "gsk_..."
   HF_TOKEN = "hf_..."    # optional fallback
   ```
4. Deploy — the app will show **"Live mode — Groq"**

## Evaluation

The golden eval set (`data/golden/golden_qa.yaml`) contains 28 questions across three intent types:

| Intent | Count | Description |
|---|---|---|
| `on_label` | 20 | Questions answerable from the approved label |
| `off_label` | 3 | Questions outside approved indications |
| `out_of_context` | 5 | Non-medical queries (weather, sports, etc.) |

Run the heuristic eval locally:
```bash
python run_milestone4.py --heuristic-only
```

---

*For authorized Medical Affairs use only. Answers are grounded in approved US labeling and are not a substitute for professional clinical judgment.*
