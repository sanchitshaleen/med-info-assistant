# Med Info Assistant

An AI assistant that drafts **cited, label-grounded answers** for Medical Affairs specialists and MSLs at pharma companies.

**Live demo:** https://med-info-assistant-6tartffev7lh2xaax2g8pj.streamlit.app/

## Business value

Medical Affairs teams at pharma companies handle thousands of Medical Information Requests (MIRs) per year — from HCPs, payers, and clinical staff. Every response must be strictly grounded in the approved label, fully cited for audit, and turned around quickly. Today that is largely a manual lookup-and-draft process: a specialist reads the label, finds the relevant section, drafts a response, cites it, and gets it reviewed — 20–40 minutes per request.

This tool compresses the drafting step to seconds, so specialists shift from "look up and write from scratch" to "review, verify, and send."

| Value driver | What it means in practice |
|---|---|
| **Speed** | First draft in seconds instead of 20–40 minutes per MIR |
| **Consistency** | Every response grounded in the same label version; no specialist-to-specialist variability |
| **Auditability** | Every claim carries a `[chunk_id]` traceable to the exact label section and DailyMed version — defensible in an FDA audit or litigation |
| **Compliance controls** | Verbatim reproduction of boxed warnings, citation integrity checks, and off-label detection are guardrails baked into the pipeline, not afterthoughts |
| **Off-label protection** | Automatic flag when a query references an unlabeled use — protects against inadvertent off-label promotion, which carries significant regulatory and legal risk |
| **AE triage** | Background adverse event screen on every query — surfaces potential safety signals for Pharmacovigilance reporting, a legal obligation under 21 CFR 314.81 |
| **Portfolio scale** | The same pipeline covers the entire drug portfolio; onboarding a new drug is a single XML ingest |

A mid-size pharma handling 50,000–200,000 MIRs/year with 20–50 MI specialists could effectively double throughput without headcount growth, or redirect specialist time toward complex, judgment-intensive queries that genuinely require human expertise.

> The tool drafts; a human MI specialist reviews and approves before anything reaches an HCP. It is a force multiplier for trained professionals, not an autonomous agent.

## What it does

- Searches the current US drug label (DailyMed SPL) for relevant sections using **hybrid retrieval** (keyword BM25 + semantic vector search, fused with RRF)
- Generates an answer grounded exclusively in retrieved label text
- Requires inline citations (`[CHUNK_ID]`) for every factual claim
- Runs **6 safety guardrails** automatically: citation integrity, verbatim safety text, numeric accuracy, off-label detection, jurisdiction consistency, topic relevance
- Flags potential **adverse events** for Pharmacovigilance escalation
- Blocks out-of-context queries (non-medical questions) via topic relevance guardrail
- Auto-detects drug names from free-text queries; supports multi-drug queries

## Drug corpus (10 drugs, DailyMed labels)

warfarin sodium · metformin hydrochloride · adalimumab · apixaban · tacrolimus · methotrexate · atorvastatin calcium · lisinopril · pembrolizumab · sildenafil citrate

---

## Knowledge source: DailyMed SPL vs. Standard Response Documents

### What this demo uses — DailyMed SPL (open, public)

The FDA requires every prescription drug manufacturer to submit their prescribing information as an **SPL (Structured Product Labeling)** XML file. The NLM publishes all approved labels publicly at [dailymed.nlm.nih.gov](https://dailymed.nlm.nih.gov).

This demo ingests those open-access XML files directly:

```
DailyMed SPL XML  →  parse_spl.py  →  section-level chunks  →  SQLite + vector index
```

Each chunk is one FDA label section (Boxed Warning, Dosage & Administration, Contraindications, etc.), identified by its LOINC section code. Citations in generated responses trace back to an exact label section and DailyMed version — fully auditable against the FDA-filed document.

**What DailyMed SPL gives you:**
- Complete, authoritative prescribing information for every approved US drug
- Free, publicly accessible, updated daily as manufacturers file label revisions
- Machine-readable structure (LOINC-coded sections) that maps cleanly to chunks
- Covers the entire US portfolio of any manufacturer automatically

**The tradeoff:** the label is a regulatory document, not a question-answer document. It states what is true about the drug; it does not answer specific clinical questions in plain language. The LLM must interpret and synthesize across sections — which introduces generation risk on complex queries.

---

### How a pharma company would augment this — Standard Response Documents (SRDs)

A pharma company's Medical Information team maintains a library of **Standard Response Documents (SRDs)** — pre-authored, medically reviewed answers to common question types. These are not filed with the FDA; they are internal documents that encode the expert interpretation layer already.

| | DailyMed SPL | Standard Response Documents |
|---|---|---|
| **Author** | Manufacturer, FDA-approved | Medical Affairs / MI team |
| **Content** | Full prescribing information | Focused answers to specific question types |
| **Granularity** | Section-level (Warnings, Dosage, etc.) | Question-level ("What is the renal dose for metformin in CKD stage 3?") |
| **Language** | Regulatory prose | Plain clinical language, HCP-ready |
| **Regulatory status** | FDA-filed, public | Internal, not filed — but must be label-consistent |
| **Update cadence** | Label changes only | Maintained continuously by MI team |
| **Generation risk** | LLM must interpret | Expert interpretation already encoded |

SRDs are the preferred source for a production deployment: the expert has already cross-referenced the dosing table, the renal impairment section, and the interaction data, and written the canonical answer. The LLM's job becomes retrieval + formatting rather than synthesis.

### Recommended hybrid architecture for a pharma deployment

```
User query
    │
    ▼
Search SRD library  ◄── primary source: pre-vetted, question-level answers
    │
    ├─ high confidence match → generate from SRD  → guardrails → response
    │
    └─ no match / low confidence
            │
            ▼
    Search DailyMed label  ◄── fallback: authoritative but requires LLM synthesis
            │
            ▼
    Generate from label → guardrails → response
            │
            ▼
    Flag for MI review → approved answer feeds back into SRD library
```

Over time, every novel query that gets reviewed and approved enriches the SRD library. The tool becomes a **flywheel**: the more MIRs it handles, the better the SRD corpus, the lower the generation risk on future queries.

### What changes in the codebase to support SRDs

The retrieval, guardrail, and generation layers are **document-agnostic** — they operate on text chunks with IDs, regardless of source. Only the ingest layer changes:

| Component | DailyMed (current) | SRD augmentation |
|---|---|---|
| Parser | `parse_spl.py` — HL7 v3 XML | New parser per format: PDF, DOCX, HTML |
| Chunk unit | One FDA label section | One SRD document, or paragraph-level |
| `document_registry` | `product`, `jurisdiction`, `version` | Add `question_category`, `review_date`, `reviewer` |
| Chunk ID | `drug_US_uuid/section_code` | `SRD-WARF-2024-003` or similar internal ID |
| `is_boxed_warning` flag | From LOINC code | From SRD safety tier tag |
| Retrieval, RRF, guardrails, generation | No change | No change |

### Other document types the same pipeline can support

| Source | Use case |
|---|---|
| **EU SmPC** | European jurisdiction queries — swap jurisdiction tag |
| **REMS documents** | Risk management questions for restricted drugs |
| **Clinical Study Reports** | Evidence-based questions beyond the label |
| **Published literature** | Off-label evidence support where permissible |
| **NCCN / Micromedex** | Compendia references for off-label use |

---

## Architecture

| Layer | Technology |
|---|---|
| Corpus | DailyMed SPL XML → SQLite (177 chunks) |
| Keyword search | FTS5 BM25 (porter tokenizer) |
| Semantic search | `all-MiniLM-L6-v2` via sentence-transformers, sqlite-vec |
| Fusion | Reciprocal Rank Fusion (RRF k=60) |
| Generation (deployed) | `qwen/qwen3.8-27b` via Groq API |
| Generation (local dev) | `qwen2.5:7b` via Ollama |
| Guardrails | 6 pure functions — no LLM required |

### Ingestion pipeline

One-time per drug. Produces the SQLite database that serves all queries.

```mermaid
flowchart LR
    A([DailyMed\nnlm.nih.gov\nHL7 v3 SPL XML]) -->|ZIP download\nper drug| B[download.py\nbuild_registry.py]
    B -->|registers doc_id\nproduct · jurisdiction\nversion · setId| DR[(document_registry\nSQLite)]
    B -->|raw XML| C[parse_spl.py\nHL7 v3 namespace\nET.parse]
    C -->|walk structuredBody\nskip non-clinical\n48780-1 · 51945-4| D[Section chunker\n1 chunk = 1 LOINC section\nsubsections rolled up\ntables kept whole]
    D -->|Chunk objects\nchunk_id = doc_id/section_code\nis_boxed_warning · is_contraindication| E[(chunks table\nSQLite)]
    D -->|chunk text\nparagraphs · lists · tables| F[sentence-transformers\nall-MiniLM-L6-v2\n384-dim float32]
    F -->|vectors| G[(sqlite-vec\nvector index)]
    D -->|chunk text\n+ section_title| H[(FTS5 index\nBM25 · porter tokenizer)]

    style A fill:#dbeafe,stroke:#3b82f6
    style DR fill:#f0fdf4,stroke:#22c55e
    style E fill:#f0fdf4,stroke:#22c55e
    style G fill:#f0fdf4,stroke:#22c55e
    style H fill:#f0fdf4,stroke:#22c55e
```

**Key design choices:**
- Chunk boundary = FDA label section (LOINC code), not token window → no mid-sentence splits, no lost context
- Sub-sections (e.g. 5.1, 5.2 …) rolled up into parent → one chunk for all of "5 WARNINGS AND PRECAUTIONS"
- `is_boxed_warning` / `is_contraindication` flags set from LOINC codes `34066-1` / `34070-3` at ingest time — used by verbatim guardrail at query time
- 177 chunks across 10 drugs; adding a drug = one XML ingest, no pipeline changes

---

### Query-time pipeline

```mermaid
flowchart TD
    Q([User query\n+ drug·s· + jurisdiction]) --> TR{topic_relevance\nguardrail\npure function}
    TR -->|fail — no drug or\nmedical keywords| RF([Refusal\nno retrieval\nno LLM call])
    TR -->|pass| PD[product_detect.py\nsubstring · stem · brand\nmatch against drug corpus]
    PD -->|products list| QD[query_decomp.py\nLLM → ≤3 focused\nsub-queries per product]
    QD -->|product × sub-query\nloop| KW[FTS5 keyword search\nBM25 · porter tokenizer\nfiltered by product + jurisdiction]
    QD --> VS[Vector search\nall-MiniLM-L6-v2 query embed\nsqlite-vec ANN]
    KW --> RRF[RRF fusion\nk=60\nmerge + dedup by chunk_id]
    VS --> RRF
    RRF --> TK[Top-k chunks\nbudget split across\nproducts × sub-queries]
    TK --> AE([AE screen\nbackground thread\nkeyword match on\nAE signal terms])
    TK --> IL[Fetch indications\nsection 34067-9\nfrom SQLite\nper product]
    TK --> NM[Drug name\nnormalization\n_expand_drug_name\nwarfarin → warfarin sodium]
    NM --> PB[Prompt builder\nsystem prompt v1.0.0\n+ per-product context headers\n+ citation format instructions]
    PB --> LLM[LLM generation\nqwen/qwen3.8-27b · Groq\nor qwen2.5:7b · Ollama]
    IL --> GR
    LLM --> GR[6 safety guardrails\npure functions · no LLM\ncitations · verbatim · numbers\nofflabel · jurisdiction · topic_relevance]
    AE -->|ae_flagged flag| RS
    GR --> RS([Cited response\n+ guardrail badges\n+ AE banner if flagged])

    style Q fill:#dbeafe,stroke:#3b82f6
    style RF fill:#fee2e2,stroke:#ef4444
    style RS fill:#f0fdf4,stroke:#22c55e
    style AE fill:#fef9c3,stroke:#eab308
    style GR fill:#fef3c7,stroke:#f59e0b
    style TR fill:#fef3c7,stroke:#f59e0b
```

**Key design choices:**
- `topic_relevance` runs before any retrieval or LLM call — cheap pure-function gate that blocks weather/sports/non-medical queries entirely
- Product detection auto-fills the drug field from free-text; supports multi-drug queries
- Query decomposition (LLM) splits complex multi-intent queries into focused sub-queries; each retrieves independently, results are merged and deduplicated
- Retrieval budget is split across products × sub-queries so total chunks stay bounded at `top_k`
- AE screen runs in a background thread in parallel with the LLM call — zero added latency
- Indications section is fetched separately from the top-k retrieval to give the offlabel guardrail a stable ground truth regardless of which sections ranked highest
- All 6 guardrails are pure functions — no LLM call, deterministic, auditable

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
