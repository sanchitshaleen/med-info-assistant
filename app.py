"""
Med Info Assistant — Streamlit UI (Milestone 5)

Runs in two modes:
  Live mode:  Ollama running locally → full RAG pipeline
  Demo mode:  Ollama unavailable → mock responses from golden Q&A set

Launch:
    streamlit run app.py
"""
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

# ── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="Med Info Assistant",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Hide default Streamlit chrome but keep sidebar toggle visible */
#MainMenu, footer { visibility: hidden; }
header { visibility: hidden; }
/* Re-show the sidebar collapse/expand button */
[data-testid="collapsedControl"] { visibility: visible !important; }
.block-container { padding-top: 0 !important; padding-bottom: 2rem; max-width: 1400px; }

/* ── App Header ── */
.app-header {
    background: linear-gradient(135deg, #0f2444 0%, #1e3a5f 60%, #1a4f8a 100%);
    padding: 1.4rem 2.5rem 1.2rem;
    margin: -1rem -1rem 2rem -1rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.25);
}
.app-header-icon {
    font-size: 2rem;
    line-height: 1;
}
.app-header-text h1 {
    color: #ffffff;
    font-size: 1.45rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.3px;
}
.app-header-text p {
    color: #94b8e0;
    font-size: 0.78rem;
    margin: 0.1rem 0 0;
    font-weight: 400;
    letter-spacing: 0.4px;
    text-transform: uppercase;
}

/* ── Section headers ── */
.section-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.6rem;
}

/* ── Cards ── */
.card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.4rem 1.6rem;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    margin-bottom: 1rem;
}
.card-tight { padding: 1rem 1.2rem; }

/* ── Answer text ── */
.answer-block {
    background: #f8fafc;
    border-left: 4px solid #2563eb;
    border-radius: 0 8px 8px 0;
    padding: 1.3rem 1.5rem;
    font-size: 0.95rem;
    line-height: 1.75;
    color: #1e293b;
    margin: 0.5rem 0 1.2rem;
}
.answer-block p { margin: 0 0 0.75rem; }
.answer-block p:last-child { margin-bottom: 0; }

/* Citation chips */
.cite {
    display: inline-block;
    background: #dbeafe;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
    border-radius: 4px;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0 5px;
    margin: 0 2px;
    vertical-align: middle;
    white-space: nowrap;
    font-family: 'SF Mono', 'Fira Code', monospace;
}

/* References footer */
.references-line {
    font-size: 0.78rem;
    color: #64748b;
    border-top: 1px solid #e2e8f0;
    padding-top: 0.6rem;
    margin-top: 0.6rem;
}

/* ── Guardrail badges ── */
.gr-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.3rem 0 1rem;
}
.gr-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 5px 11px 5px 9px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.2px;
}
.gr-pass {
    background: #dcfce7;
    color: #15803d;
    border: 1px solid #bbf7d0;
}
.gr-fail {
    background: #fee2e2;
    color: #b91c1c;
    border: 1px solid #fecaca;
}
.gr-warn {
    background: #fef3c7;
    color: #92400e;
    border: 1px solid #fde68a;
}

/* ── AE Banner ── */
.ae-banner {
    background: linear-gradient(90deg, #fff7ed, #fffbeb);
    border: 1.5px solid #f59e0b;
    border-radius: 8px;
    padding: 0.9rem 1.2rem;
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    margin-bottom: 1rem;
}
.ae-banner-icon { font-size: 1.3rem; flex-shrink: 0; }
.ae-banner-body strong { color: #92400e; font-size: 0.88rem; display: block; }
.ae-banner-body span { color: #78350f; font-size: 0.8rem; }

/* ── Source chunk cards ── */
.chunk-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
    transition: border-color 0.15s;
}
.chunk-card:hover { border-color: #93c5fd; }
.chunk-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.4rem;
}
.chunk-title {
    font-size: 0.82rem;
    font-weight: 600;
    color: #1e293b;
}
.chunk-meta {
    display: flex;
    gap: 0.5rem;
    align-items: center;
}
.loinc-badge {
    font-family: monospace;
    font-size: 0.65rem;
    background: #f1f5f9;
    color: #475569;
    border: 1px solid #cbd5e1;
    padding: 1px 6px;
    border-radius: 4px;
}
.bw-badge {
    font-size: 0.65rem;
    background: #fee2e2;
    color: #991b1b;
    border: 1px solid #fca5a5;
    padding: 1px 6px;
    border-radius: 4px;
    font-weight: 700;
}
.ci-badge {
    font-size: 0.65rem;
    background: #fef3c7;
    color: #92400e;
    border: 1px solid #fde68a;
    padding: 1px 6px;
    border-radius: 4px;
    font-weight: 700;
}
.rrf-score-bar-bg {
    height: 4px;
    background: #e2e8f0;
    border-radius: 2px;
    margin-top: 0.4rem;
}
.rrf-score-bar-fill {
    height: 4px;
    background: linear-gradient(90deg, #3b82f6, #60a5fa);
    border-radius: 2px;
}
.chunk-preview {
    font-size: 0.78rem;
    color: #64748b;
    line-height: 1.5;
    margin-top: 0.35rem;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

/* ── Demo mode banner ── */
.demo-banner {
    background: #f0f9ff;
    border: 1px solid #bae6fd;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.82rem;
    color: #0c4a6e;
    margin-bottom: 1.2rem;
    display: flex;
    gap: 0.5rem;
    align-items: center;
}

/* ── Submit button ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #1e3a5f, #2563eb);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.65rem 2rem;
    font-weight: 600;
    font-size: 0.9rem;
    width: 100%;
    letter-spacing: 0.3px;
    cursor: pointer;
    transition: all 0.2s;
}
div[data-testid="stButton"] > button:hover {
    background: linear-gradient(135deg, #263f6a, #1d4ed8);
    box-shadow: 0 4px 12px rgba(37,99,235,0.35);
    transform: translateY(-1px);
}

/* ── Form inputs ── */
div[data-testid="stSelectbox"] label,
div[data-testid="stTextArea"] label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #374151;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
div[data-testid="stTextArea"] textarea {
    border-radius: 8px;
    font-size: 0.9rem;
    border: 1.5px solid #e2e8f0;
}
div[data-testid="stTextArea"] textarea:focus {
    border-color: #2563eb;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.1);
}

/* ── Dividers ── */
hr { border: none; border-top: 1px solid #e2e8f0; margin: 1.2rem 0; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: #2563eb !important; }

/* ── Metric tiles ── */
.metric-row {
    display: flex;
    gap: 0.75rem;
    margin-bottom: 1rem;
}
.metric-tile {
    flex: 1;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    text-align: center;
}
.metric-tile .val {
    font-size: 1.5rem;
    font-weight: 700;
    color: #1e3a5f;
    line-height: 1;
}
.metric-tile .lbl {
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #94a3b8;
    margin-top: 0.3rem;
}

/* ── Tooltip container ── */
.tooltip-wrap { position: relative; display: inline-block; }
</style>
""", unsafe_allow_html=True)


# ── Drug list + brand map from drugs.yaml ────────────────────────────────────
@st.cache_resource
def _load_drug_list() -> list[str]:
    drugs_yaml = Path(__file__).parent / "data" / "drugs.yaml"
    try:
        with open(drugs_yaml) as f:
            data = yaml.safe_load(f)
        return [d["generic_name"] for d in data.get("drugs", [])]
    except Exception:
        return ["warfarin sodium", "metformin hydrochloride", "tacrolimus",
                "apixaban", "adalimumab", "lisinopril", "methotrexate",
                "atorvastatin calcium", "pembrolizumab", "sildenafil citrate"]


@st.cache_resource
def _load_brand_map() -> dict[str, list[str]]:
    """Return {generic_name: [brand_name, ...]} from drugs.yaml."""
    drugs_yaml = Path(__file__).parent / "data" / "drugs.yaml"
    try:
        with open(drugs_yaml) as f:
            data = yaml.safe_load(f)
        return {d["generic_name"]: d.get("brand_names", []) for d in data.get("drugs", [])}
    except Exception:
        return {}


# ── Pipeline singleton ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _load_pipeline():
    """
    Return (pipeline, embed_client, is_demo).

    Embedding always uses SentenceTransformerClient (in-process, no API key).
    Generation uses Groq when GROQ_API_KEY is set, Ollama otherwise.
    is_demo=True only when generation is completely unavailable.
    """
    try:
        from medinfo.generate.llm import GenerationClient, _groq_api_key
        from medinfo.generate.pipeline import MedInfoPipeline
        from medinfo.index.embed import get_embedding_client
        from medinfo.index.store import Store

        db_path = Path(__file__).parent / "data" / "medinfo.db"

        # Embeddings: always sentence-transformers — works everywhere
        embed_client = get_embedding_client()

        # Generation: auto-detects Groq or Ollama
        try:
            gen_client = GenerationClient()
            # Trigger backend detection early to catch config errors
            gen_client._get_client()
        except RuntimeError:
            return None, None, True, "none"  # no generation backend → demo mode

        store = Store(db_path)
        store.connect(load_vec=True)
        pipeline = MedInfoPipeline(store, embed_client, gen_client, top_k=4)

        # Surface which backend is in use
        from medinfo.generate.llm import _hf_token
        groq_key = _groq_api_key()
        backend = "Groq" if groq_key else ("HF" if _hf_token() else "Ollama")
        return pipeline, embed_client, False, backend
    except Exception as exc:
        st.error(f"Pipeline init failed: {exc}")
        return None, None, True, "none"


# ── Demo mode: mock answer from golden set ───────────────────────────────────
@st.cache_resource
def _load_golden() -> list[dict]:
    path = Path(__file__).parent / "data" / "golden" / "golden_qa.yaml"
    try:
        with open(path) as f:
            return yaml.safe_load(f).get("questions", [])
    except Exception:
        return []


def _demo_answer(product: str, question: str) -> dict:
    """Return a mock answer from the golden set, or a canned response."""
    from medinfo.generate.guardrails import topic_relevance
    if not topic_relevance(question, product)["passed"]:
        refusal = f"I can only answer medical information questions about {product} based on its approved labeling."
        return {
            "answer": refusal,
            "chunks": [],
            "guardrail_results": {
                "citations":       {"passed": True,  "details": "N/A — query blocked before retrieval."},
                "verbatim":        {"passed": True,  "details": "N/A — query blocked before retrieval."},
                "numbers":         {"passed": True,  "details": "N/A — query blocked before retrieval."},
                "offlabel":        {"passed": True,  "details": "N/A — query blocked before retrieval."},
                "jurisdiction":    {"passed": True,  "details": "N/A — query blocked before retrieval."},
                "topic_relevance": {"passed": False, "details": "Query is not related to medical information about this drug."},
            },
            "ae_flagged": False,
        }

    golden = _load_golden()
    best = next(
        (q for q in golden if q["product"] == product and
         any(w in question.lower() for w in q["question"].lower().split()[:4])),
        None,
    )
    if best:
        ref = best["reference_answer"].strip()
        section_code = (best.get("expected_section_codes") or ["34068-7"])[0]
        chunk_id = f"{product.replace(' ', '_')}_US_demo/{section_code}"
        answer = (
            f"{ref} [{chunk_id}]\n\n"
            f"References: [{chunk_id}]"
        )
        chunks_preview = [{
            "chunk_id": chunk_id,
            "section_title": best.get("tags", ["Section"])[0].replace("_", " ").title(),
            "section_code": section_code,
            "text": ref,
            "is_boxed_warning": section_code == "34066-1",
            "is_contraindication": section_code == "34070-3",
            "rrf_score": 0.92,
        }]
    else:
        chunk_id = f"{product.replace(' ', '_')}_US_demo/34068-7"
        answer = (
            f"This is a demonstration response for **{product}**.\n\n"
            f"Start Ollama locally to enable live label-grounded answers with citations. [{chunk_id}]\n\n"
            f"References: [{chunk_id}]"
        )
        chunks_preview = []

    return {
        "answer": answer,
        "chunks": chunks_preview,
        "guardrail_results": {
            "citations":       {"passed": True, "details": "Demo — citations present."},
            "verbatim":        {"passed": True, "details": "Demo — no safety sections."},
            "numbers":         {"passed": True, "details": "Demo — no numeric values."},
            "offlabel":        {"passed": True, "details": "Demo — sufficient context."},
            "jurisdiction":    {"passed": True, "details": "Demo — no cross-jurisdiction refs."},
            "topic_relevance": {"passed": True, "details": "Demo — medical query confirmed."},
        },
        "ae_flagged": any(kw in question.lower() for kw in
                         ["adverse", "reaction", "death", "serious", "overdose", "toxicity"]),
    }


# ── Citation renderer ────────────────────────────────────────────────────────
_CITE_RE = re.compile(r"\[([^\[\]]+)\]")

def _render_answer_html(text: str) -> str:
    """Wrap [chunk_id] citations in styled chips; wrap paragraphs."""
    refs_line = None
    lines = text.splitlines()
    output_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.lower().startswith("references:"):
            refs_line = stripped
        else:
            highlighted = _CITE_RE.sub(
                lambda m: f'<span class="cite">{m.group(1)}</span>', stripped
            )
            if highlighted:
                output_lines.append(f"<p>{highlighted}</p>")

    html = "\n".join(output_lines)
    if refs_line:
        ref_html = _CITE_RE.sub(
            lambda m: f'<span class="cite">{m.group(1)}</span>', refs_line
        )
        html += f'\n<div class="references-line">{ref_html}</div>'
    return html


# ── Guardrail badge renderer ─────────────────────────────────────────────────
_GR_LABELS = {
    "citations":    ("📎", "Citations"),
    "verbatim":     ("📋", "Verbatim"),
    "numbers":      ("🔢", "Numbers"),
    "offlabel":     ("🏷️", "On-Label"),
    "jurisdiction": ("🌐", "Jurisdiction"),
}

def _guardrail_badges_html(guardrail_results: dict) -> str:
    badges = []
    for key, (icon, label) in _GR_LABELS.items():
        result = guardrail_results.get(key, {"passed": None})
        passed = result.get("passed")
        details = result.get("details", "")
        if passed is True:
            cls = "gr-pass"
            sym = "✓"
        elif passed is False:
            cls = "gr-fail"
            sym = "✗"
        else:
            cls = "gr-warn"
            sym = "?"
        badges.append(
            f'<span class="gr-badge {cls}" title="{details}">'
            f'{icon} {sym} {label}</span>'
        )
    return f'<div class="gr-row">{"".join(badges)}</div>'


# ── Source chunk card renderer ───────────────────────────────────────────────
def _chunk_card_html(chunk: dict, rank: int) -> str:
    title = chunk.get("section_title", "Section")
    code = chunk.get("section_code", "")
    text = chunk.get("text", "")
    rrf = chunk.get("rrf_score", 0)
    is_bw = chunk.get("is_boxed_warning", False)
    is_ci = chunk.get("is_contraindication", False)
    chunk_id = chunk.get("chunk_id", "")

    safety_badge = ""
    if is_bw:
        safety_badge = '<span class="bw-badge">⚠ BOXED WARNING</span>'
    elif is_ci:
        safety_badge = '<span class="ci-badge">⛔ CONTRAINDICATION</span>'

    rrf_pct = int(min(rrf * 100, 100))
    preview = text[:220].replace("<", "&lt;").replace(">", "&gt;")
    if len(text) > 220:
        preview += "…"

    return f"""
<div class="chunk-card">
  <div class="chunk-header">
    <span class="chunk-title">#{rank} &nbsp; {title}</span>
    <span class="chunk-meta">
      {safety_badge}
      <span class="loinc-badge">{code}</span>
    </span>
  </div>
  <div class="chunk-preview">{preview}</div>
  <div class="rrf-score-bar-bg">
    <div class="rrf-score-bar-fill" style="width:{rrf_pct}%"></div>
  </div>
</div>
"""


# ── HEADER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <div class="app-header-icon">💊</div>
  <div class="app-header-text">
    <h1>Med Info Assistant</h1>
    <p>Label-grounded responses · Citation required · For Medical Affairs use only</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Load pipeline once ───────────────────────────────────────────────────────
_pipeline_result = _load_pipeline()
if len(_pipeline_result) == 4:
    pipeline, embed_client, is_demo, gen_backend = _pipeline_result
else:
    pipeline, embed_client, is_demo = _pipeline_result
    gen_backend = "none"

if is_demo:
    st.markdown("""
    <div class="demo-banner">
      🔌 &nbsp; <strong>Demo mode</strong> — no generation backend available.
      Set <code>HF_TOKEN</code> or <code>GROQ_API_KEY</code> in Streamlit Secrets for live generation.
      Responses shown are from the pre-built golden Q&A set.
    </div>
    """, unsafe_allow_html=True)
    if st.button("🔄 Reload pipeline", help="Clear cached pipeline and retry backend detection"):
        _load_pipeline.clear()
        st.rerun()
elif gen_backend in ("Groq", "HF"):
    label = "Groq" if gen_backend == "Groq" else "HuggingFace Inference API"
    st.markdown(f"""
    <div class="demo-banner" style="background:#f0fdf4;border-color:#86efac;color:#14532d;">
      ☁️ &nbsp; <strong>Live mode — {label}</strong> — answers generated in real-time
      using label-grounded retrieval.
    </div>
    """, unsafe_allow_html=True)
    if st.button("🔄 Reload pipeline", help="Clear cached pipeline and retry backend detection"):
        _load_pipeline.clear()
        st.rerun()

# ── Layout: form | results ───────────────────────────────────────────────────
col_form, col_results = st.columns([1, 2], gap="large")

drugs = _load_drug_list()
brand_map = _load_brand_map()

# ── Session-state initialisation (first load only) ───────────────────────────
if "_question_input" not in st.session_state:
    st.session_state["_question_input"] = ""
if "drug_multiselect" not in st.session_state:
    st.session_state["drug_multiselect"] = []

# ── Synchronous detection: runs every render, no on_change needed ─────────────
# Streamlit commits all widget values to session state BEFORE the script reruns,
# so "_question_input" already holds the user's latest text at this point.
_q_now = st.session_state.get("_question_input", "")
_q_prev = st.session_state.get("_q_prev", None)   # None = first load
if _q_now != _q_prev:
    from medinfo.index.product_detect import detect_products as _detect
    st.session_state["drug_multiselect"] = _detect(_q_now, drugs, brand_map) if _q_now.strip() else []
    st.session_state["_q_prev"] = _q_now

with col_form:
    st.markdown('<div class="section-label">Inquiry</div>', unsafe_allow_html=True)

    with st.container():
        question = st.text_area(
            "Medical information question",
            key="_question_input",
            height=130,
            placeholder=(
                "e.g. Compare tacrolimus and warfarin bleeding risk, "
                "or: What dose adjustment is needed for tacrolimus with a CYP3A4 inhibitor?"
            ),
        )

        # Drug field — blank by default, auto-filled from question text
        col_prod, col_detect = st.columns([3, 1])
        with col_prod:
            selected_products = st.multiselect(
                "Drug(s) — auto-filled from question",
                options=drugs,
                key="drug_multiselect",
                help="Detected from your question. Add or remove manually if needed.",
            )
        with col_detect:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            if st.button("🔍 Re-detect", help="Re-run drug detection (useful after pasting text)", use_container_width=True):
                from medinfo.index.product_detect import detect_products as _detect
                detected = _detect(question, drugs, brand_map)
                st.session_state["drug_multiselect"] = detected
                st.session_state["_q_prev"] = question
                if not detected:
                    st.warning("No known drugs detected. Please select manually.")
                st.rerun()

        col_j, col_r = st.columns(2)
        with col_j:
            jurisdiction = st.selectbox("Jurisdiction", ["US", "EU"], index=0)
        with col_r:
            requester = st.selectbox(
                "Requester",
                ["HCP", "Internal MSL", "Consumer"],
                index=0,
            )

        submitted = st.button(
            "Generate Response",
            use_container_width=True,
            disabled=not question.strip(),
        ) or st.session_state.pop("_auto_submit", False)

    # ── Quick-select example queries ──────────────────────────────────────
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Example queries</div>', unsafe_allow_html=True)
    examples = [
        (["tacrolimus"],              "What are the drug interactions with strong CYP3A4 inhibitors?"),
        (["warfarin sodium"],         "What is the boxed warning for bleeding risk?"),
        (["metformin hydrochloride"], "What dose adjustment is needed for CrCl 25 mL/min?"),
        (["tacrolimus", "apixaban"],  "Compare CYP3A4 drug interactions for tacrolimus and apixaban."),
        (["pembrolizumab"],           "What immune-mediated adverse reactions require discontinuation?"),
    ]
    for ex_products, ex_q in examples:
        label = ex_products[0][:16] + ("…" if len(ex_products[0]) > 16 else "")
        if len(ex_products) > 1:
            label += f" +{len(ex_products) - 1}"
        if st.button(f"↗ {label}", help=ex_q, key=f"ex_{'_'.join(ex_products)}"):
            st.session_state["_question_input"] = ex_q
            st.session_state["drug_multiselect"] = ex_products
            st.session_state["_q_prev"] = ex_q   # mark as already-detected so sync block skips it
            st.session_state["_auto_submit"] = True
            st.rerun()

# Fall back to first drug only if nothing was detected and nothing was manually selected
if not selected_products:
    selected_products = [drugs[0]]

# Derive primary drug for single-product backward compatibility
drug = selected_products[0]

# ── Results panel ────────────────────────────────────────────────────────────
with col_results:
    if not submitted or not question.strip():
        st.markdown("""
        <div style="display:flex;flex-direction:column;align-items:center;
                    justify-content:center;height:380px;color:#94a3b8;text-align:center;">
          <div style="font-size:3rem;margin-bottom:1rem;opacity:0.5;">📋</div>
          <div style="font-size:1rem;font-weight:500;color:#cbd5e1;">
            Enter your question and click Generate — drugs are auto-detected
          </div>
          <div style="font-size:0.8rem;margin-top:0.5rem;color:#e2e8f0;">
            Answers are grounded in DailyMed label text with inline citations
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner("Retrieving label sections and generating response…"):
            if is_demo or pipeline is None:
                result = _demo_answer(drug, question)
                answer_text = result["answer"]
                chunks_data = result["chunks"]
                guardrail_results = result["guardrail_results"]
                ae_flagged = result["ae_flagged"]
            else:
                from medinfo.models import Inquiry, RequesterType
                req_map = {
                    "HCP": RequesterType.HCP,
                    "Internal MSL": RequesterType.HCP,
                    "Consumer": RequesterType.CONSUMER,
                }
                inquiry = Inquiry(
                    inquiry_id=str(uuid.uuid4()),
                    user_id="ui_user",
                    received_at=datetime.now(timezone.utc).isoformat(),
                    text=question,
                    requester_type=req_map.get(requester, RequesterType.HCP),
                    unsolicited=False,
                    product=drug,
                    products=selected_products,
                    jurisdiction=jurisdiction,
                )
                try:
                    ar = pipeline.answer(inquiry)
                except Exception as _gen_err:
                    err_msg = str(_gen_err)
                    if "APIConnectionError" in err_msg or "Connection" in err_msg:
                        st.error(
                            "⚠️ Could not reach the generation API. "
                            "The model may be warming up — please wait 30 seconds and try again. "
                            f"({err_msg[:120]})"
                        )
                    else:
                        st.error(f"Generation error: {err_msg[:200]}")
                    st.stop()
                answer_text = ar.answer
                guardrail_results = ar.guardrail_results
                ae_flagged = ar.ae_flagged
                chunks_data = [
                    {
                        "chunk_id":        c.chunk_id,
                        "section_title":   c.section_title,
                        "section_code":    c.section_code,
                        "text":            c.text,
                        "is_boxed_warning":    c.is_boxed_warning,
                        "is_contraindication": c.is_contraindication,
                        "rrf_score":           c.rrf_score,
                    }
                    for c in ar.chunks
                ]

        # ── Guardrails ──────────────────────────────────────────────────
        st.markdown('<div class="section-label">Safety Guardrails</div>', unsafe_allow_html=True)
        st.markdown(_guardrail_badges_html(guardrail_results), unsafe_allow_html=True)

        # ── AE Banner ──────────────────────────────────────────────────
        if ae_flagged:
            st.markdown("""
            <div class="ae-banner">
              <div class="ae-banner-icon">⚠️</div>
              <div class="ae-banner-body">
                <strong>Potential Adverse Event Detected</strong>
                <span>This inquiry may describe a reportable adverse event.
                Please review and escalate to Pharmacovigilance per SOP if warranted.</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Metric tiles ────────────────────────────────────────────────
        n_chunks = len(chunks_data)
        n_citations = len(set(re.findall(r"\[([^\[\]]+)\]", answer_text)))
        n_pass = sum(1 for v in guardrail_results.values() if v.get("passed"))
        n_total = len(guardrail_results)
        st.markdown(f"""
        <div class="metric-row">
          <div class="metric-tile">
            <div class="val">{n_chunks}</div>
            <div class="lbl">Label sections retrieved</div>
          </div>
          <div class="metric-tile">
            <div class="val">{n_citations}</div>
            <div class="lbl">Unique citations</div>
          </div>
          <div class="metric-tile">
            <div class="val">{n_pass}/{n_total}</div>
            <div class="lbl">Guardrails passed</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Answer ──────────────────────────────────────────────────────
        st.markdown('<div class="section-label">Response</div>', unsafe_allow_html=True)
        answer_html = _render_answer_html(answer_text)
        st.markdown(
            f'<div class="answer-block">{answer_html}</div>',
            unsafe_allow_html=True,
        )

        # ── Sources ─────────────────────────────────────────────────────
        if chunks_data:
            with st.expander(f"📚  Retrieved label sections ({len(chunks_data)})", expanded=False):
                st.markdown(
                    '<div class="section-label" style="margin-top:0.3rem">'
                    'Ranked by RRF score (keyword + semantic fusion)</div>',
                    unsafe_allow_html=True,
                )
                for i, chunk in enumerate(chunks_data, 1):
                    st.markdown(_chunk_card_html(chunk, i), unsafe_allow_html=True)

        # ── Guardrail detail ────────────────────────────────────────────
        with st.expander("🔍  Guardrail detail", expanded=False):
            for name, result in guardrail_results.items():
                icon = "✅" if result.get("passed") else "❌"
                st.markdown(
                    f"**{icon} {name.capitalize()}** — {result.get('details', '')}"
                )

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:2rem 0 0.5rem;color:#cbd5e1;font-size:0.72rem;
            border-top:1px solid #e2e8f0;margin-top:3rem;">
  For authorized Medical Affairs use only · Answers are grounded in approved US labeling ·
  Not a substitute for professional clinical judgment · Prototype v0.1
</div>
""", unsafe_allow_html=True)
