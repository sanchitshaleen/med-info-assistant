"""
Prompt assembly for the RAG generation step.

Builds the user-turn message from:
  - inquiry metadata (product, jurisdiction, requester type)
  - retrieved chunks formatted as a labeled CONTEXT block

Citation format: [CHUNK_ID] — the model is instructed to use this inline.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..index.retrieval import RetrievedChunk

# Salt/form suffixes that appear in generic names but shouldn't be used as drug stems
_SALT_SUFFIXES = frozenset([
    "sodium", "calcium", "citrate", "hydrochloride", "sulfate", "acetate",
    "phosphate", "maleate", "tartrate", "chloride", "bromide", "fumarate",
])

_PROMPTS_DIR = Path(__file__).parents[3] / "prompts"


def load_system_prompt(version: str = "1.0.0") -> str:
    path = _PROMPTS_DIR / f"system_v{version}.txt"
    return path.read_text(encoding="utf-8")


_MAX_CHUNK_CHARS = 2000  # medical text ≈ 2 chars/token; 4 chunks × 1000 + 900 overhead ≈ 4900 tokens


def _format_chunk(chunk: RetrievedChunk) -> str:
    marker = ""
    if chunk.is_boxed_warning:
        marker = "[BOXED WARNING — REPRODUCE VERBATIM] "
    elif chunk.is_contraindication:
        marker = "[CONTRAINDICATION — REPRODUCE VERBATIM] "
    text = chunk.text[:_MAX_CHUNK_CHARS] + " [truncated]" if len(chunk.text) > _MAX_CHUNK_CHARS else chunk.text
    return f"\n--- [{chunk.chunk_id}] {chunk.section_title} ---\n{marker}{text}"


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """
    Format retrieved chunks as a labeled CONTEXT block.
    When chunks span multiple products, groups them under per-product headers.
    Boxed warnings and contraindications carry verbatim-required safety markers.
    Each chunk text is capped at _MAX_CHUNK_CHARS to stay within LLM rate limits.
    """
    # Detect multi-product: collect distinct non-empty product tags, preserve order
    seen: set[str] = set()
    products_ordered: list[str] = []
    for c in chunks:
        if c.product and c.product not in seen:
            seen.add(c.product)
            products_ordered.append(c.product)

    lines = ["=== CONTEXT ==="]

    if len(products_ordered) > 1:
        for prod in products_ordered:
            prod_chunks = [c for c in chunks if c.product == prod]
            lines.append(f"\n=== {prod.upper()} ===")
            for chunk in prod_chunks:
                lines.append(_format_chunk(chunk))
    else:
        for chunk in chunks:
            lines.append(_format_chunk(chunk))

    lines.append("\n=== END CONTEXT ===")
    return "\n".join(lines)


def _expand_drug_name(text: str, product: str) -> str:
    """
    If the question uses an abbreviated or partial drug name, expand it to the
    full generic name so the LLM never sees a mismatch between question and header.

    E.g. "warfarin" → "warfarin sodium", "metformin" → "metformin hydrochloride".
    Does nothing if the full name is already present.
    """
    if not product or product.lower() in text.lower():
        return text
    stems = [w for w in product.lower().split() if len(w) >= 5 and w not in _SALT_SUFFIXES]
    for stem in stems:
        pattern = r'\b' + re.escape(stem) + r'\b'
        if re.search(pattern, text, re.IGNORECASE):
            return re.sub(pattern, product, text, count=1, flags=re.IGNORECASE)
    return text


def build_user_message(
    inquiry_text: str,
    product: str,
    jurisdiction: str,
    requester_type: str,
    chunks: list[RetrievedChunk],
    products: list[str] | None = None,
) -> str:
    """
    Build the full user-turn message for the generation call.

    Args:
        inquiry_text:   The raw inquiry question.
        product:        Primary drug name (matches document_registry.product).
        jurisdiction:   "US" or "EU".
        requester_type: "hcp", "internal", "patient" etc.
        chunks:         Retrieved and ranked chunks from HybridRetriever.
        products:       All products when multi-product query; overrides product display.
    """
    product_display = ", ".join(products) if products and len(products) > 1 else product

    # Expand abbreviated drug names in the question so the LLM sees the full generic name
    all_products = products if products and len(products) > 1 else [product]
    normalized_text = inquiry_text
    for prod in all_products:
        normalized_text = _expand_drug_name(normalized_text, prod)

    header = (
        f"INQUIRY\n"
        f"Product: {product_display}\n"
        f"Jurisdiction: {jurisdiction}\n"
        f"Requester type: {requester_type}\n"
        f"Question: {normalized_text}"
    )
    context = build_context_block(chunks)
    citation_reminder = (
        "IMPORTANT: Every sentence in your answer MUST end with the chunk ID in square brackets "
        "copied exactly from the CONTEXT headers above (e.g. [warfarin_US_xyz/34066-1]). "
        "Do NOT write a sentence without a citation. "
        "End with: References: [id1], [id2], ..."
    )
    return f"{header}\n\n{context}\n\n{citation_reminder}\n\nDraft your cited response:"
