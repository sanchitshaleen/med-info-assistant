"""
Prompt assembly for the RAG generation step.

Builds the user-turn message from:
  - inquiry metadata (product, jurisdiction, requester type)
  - retrieved chunks formatted as a labeled CONTEXT block

Citation format: [CHUNK_ID] — the model is instructed to use this inline.
"""
from __future__ import annotations

from pathlib import Path

from ..index.retrieval import RetrievedChunk

_PROMPTS_DIR = Path(__file__).parents[3] / "prompts"


def load_system_prompt(version: str = "1.0.0") -> str:
    path = _PROMPTS_DIR / f"system_v{version}.txt"
    return path.read_text(encoding="utf-8")


_MAX_CHUNK_CHARS = 2000  # medical text ≈ 2 chars/token; 4 chunks × 1000 + 900 overhead ≈ 4900 tokens


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """
    Format retrieved chunks as a labeled CONTEXT block.
    Boxed warnings and contraindications are prefixed with safety markers
    so the model recognises them as verbatim-required sections.
    Each chunk text is capped at _MAX_CHUNK_CHARS to stay within LLM rate limits.
    """
    lines = ["=== CONTEXT ==="]
    for chunk in chunks:
        marker = ""
        if chunk.is_boxed_warning:
            marker = "[BOXED WARNING — REPRODUCE VERBATIM] "
        elif chunk.is_contraindication:
            marker = "[CONTRAINDICATION — REPRODUCE VERBATIM] "

        text = chunk.text
        if len(text) > _MAX_CHUNK_CHARS:
            text = text[:_MAX_CHUNK_CHARS] + " [truncated]"

        lines.append(
            f"\n--- [{chunk.chunk_id}] {chunk.section_title} ---\n"
            f"{marker}{text}"
        )
    lines.append("\n=== END CONTEXT ===")
    return "\n".join(lines)


def build_user_message(
    inquiry_text: str,
    product: str,
    jurisdiction: str,
    requester_type: str,
    chunks: list[RetrievedChunk],
) -> str:
    """
    Build the full user-turn message for the generation call.

    Args:
        inquiry_text:   The raw inquiry question.
        product:        Drug name (matches document_registry.product).
        jurisdiction:   "US" or "EU".
        requester_type: "hcp", "internal", "patient" etc.
        chunks:         Retrieved and ranked chunks from HybridRetriever.
    """
    header = (
        f"INQUIRY\n"
        f"Product: {product}\n"
        f"Jurisdiction: {jurisdiction}\n"
        f"Requester type: {requester_type}\n"
        f"Question: {inquiry_text}"
    )
    context = build_context_block(chunks)
    citation_reminder = (
        "IMPORTANT: Every sentence in your answer MUST end with the chunk ID in square brackets "
        "copied exactly from the CONTEXT headers above (e.g. [warfarin_US_xyz/34066-1]). "
        "Do NOT write a sentence without a citation. "
        "End with: References: [id1], [id2], ..."
    )
    return f"{header}\n\n{context}\n\n{citation_reminder}\n\nDraft your cited response:"
