"""
Parse SPL XML (HL7 v3) into section-level chunks.

Chunking rules (from spec §6):
  - One chunk per top-level section (direct child of structuredBody).
  - Sub-sections (all use LOINC 42229-5 "SPL UNCLASSIFIED") are rolled up
    into their parent section's text — never split into separate chunks.
  - Tables are kept whole under their section heading; never split across chunks.
  - Skip non-clinical sections: product data elements (48780-1) and
    package-label display panels (51945-4).

XML structure verified against live DailyMed SPL on 2026-12-28.
Namespace: urn:hl7-org:v3
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List
from xml.etree import ElementTree as ET

from ..models import Chunk

logger = logging.getLogger(__name__)

HL7_NS = "urn:hl7-org:v3"
_NS = f"{{{HL7_NS}}}"

# Sections that carry no clinical information — skip them entirely
_SKIP_CODES = {
    "48780-1",   # SPL product data elements
    "51945-4",   # Package label principal display panel
}

# Sections where text is safety-critical and must be verbatim (drives the verbatim guardrail)
BOXED_WARNING_CODE = "34066-1"
CONTRAINDICATION_CODE = "34070-3"


# ---------------------------------------------------------------------------
# Text extraction helpers
# ---------------------------------------------------------------------------

def _cell_text(el: ET.Element) -> str:
    """Extract plain text from a table cell, collapsing whitespace."""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _table_to_text(table_el: ET.Element) -> str:
    """
    Convert an HL7 <table> element to a plain-text Markdown-style table.
    Keeps the full table as one unbroken block.
    """
    rows: list[list[str]] = []

    thead = table_el.find(f"{_NS}thead")
    if thead is not None:
        for tr in thead.findall(f".//{_NS}tr"):
            cells = [_cell_text(c) for c in tr.findall(f"{_NS}th")] \
                  + [_cell_text(c) for c in tr.findall(f"{_NS}td")]
            if cells:
                rows.append(cells)
        if rows:
            # Insert a separator row after the header
            rows.insert(1, ["---"] * len(rows[0]))

    for tbody_tag in [f"{_NS}tbody", f"{_NS}tfoot"]:
        section = table_el.find(tbody_tag)
        if section is not None:
            for tr in section.findall(f".//{_NS}tr"):
                cells = [_cell_text(c) for c in tr.findall(f"{_NS}th")] \
                      + [_cell_text(c) for c in tr.findall(f"{_NS}td")]
                if cells:
                    rows.append(cells)

    if not rows:
        return ""

    max_cols = max(len(r) for r in rows)
    for r in rows:
        while len(r) < max_cols:
            r.append("")

    return "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"


def _list_to_text(list_el: ET.Element) -> str:
    """Convert an HL7 <list> element to bullet lines."""
    lines = []
    for item in list_el.findall(f"{_NS}item"):
        text = re.sub(r"\s+", " ", "".join(item.itertext())).strip()
        if text:
            lines.append(f"• {text}")
    return "\n".join(lines) + "\n" if lines else ""


def _extract_text_element(text_el: ET.Element) -> str:
    """
    Recursively extract readable text from an HL7 <text> element.
    Processes paragraphs, lists, and tables in document order.
    """
    parts: list[str] = []

    def _walk(el: ET.Element) -> None:
        tag = el.tag.replace(_NS, "")

        if tag == "table":
            parts.append(_table_to_text(el))
            return                              # tables are self-contained; don't recurse further

        if tag == "list":
            parts.append(_list_to_text(el))
            return

        if tag == "paragraph":
            text = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
            if text:
                parts.append(text + "\n")
            return

        if tag in ("br",):
            parts.append("\n")
            return

        # Generic container — walk children
        if el.text and el.text.strip():
            parts.append(el.text.strip())

        for child in el:
            _walk(child)
            if child.tail and child.tail.strip():
                parts.append(child.tail.strip())

    _walk(text_el)
    return "\n".join(p.rstrip() for p in parts if p.strip())


def _extract_section_full_text(section_el: ET.Element) -> str:
    """
    Extract all text from a section, INCLUDING all nested sub-sections.
    Sub-sections appear as <component><section> children.
    """
    parts: list[str] = []

    # Text directly in this section
    text_el = section_el.find(f"{_NS}text")
    if text_el is not None:
        t = _extract_text_element(text_el)
        if t.strip():
            parts.append(t)

    # Recurse into sub-sections (component → section)
    for component in section_el.findall(f"{_NS}component"):
        sub_section = component.find(f"{_NS}section")
        if sub_section is None:
            continue

        sub_title_el = sub_section.find(f"{_NS}title")
        sub_title = re.sub(r"\s+", " ", "".join(sub_title_el.itertext())).strip() \
            if sub_title_el is not None else ""

        sub_text = _extract_section_full_text(sub_section)

        if sub_title:
            parts.append(f"\n{sub_title}")
        if sub_text.strip():
            parts.append(sub_text)

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_spl(xml_path: str | Path, doc_id: str) -> List[Chunk]:
    """
    Parse a DailyMed SPL XML file into a list of Chunk objects.

    Args:
        xml_path: Path to the SPL XML file (extracted from DailyMed ZIP).
        doc_id:   The document registry ID for this label version.

    Returns:
        List of Chunk objects, one per top-level clinical section.
    """
    xml_path = Path(xml_path)
    logger.info("Parsing SPL XML: %s", xml_path)

    tree = ET.parse(xml_path)
    root = tree.getroot()

    struct_body = root.find(f".//{_NS}structuredBody")
    if struct_body is None:
        logger.error("No structuredBody found in %s", xml_path)
        return []

    chunks: list[Chunk] = []
    seen_codes: dict[str, int] = {}   # code → count, for unique chunk_id when code repeats

    for component in struct_body.findall(f"{_NS}component"):
        section = component.find(f"{_NS}section")
        if section is None:
            continue

        code_el = section.find(f"{_NS}code")
        if code_el is None:
            continue

        section_code = code_el.get("code", "")
        if section_code in _SKIP_CODES:
            continue

        section_display = code_el.get("displayName", "")
        title_el = section.find(f"{_NS}title")
        title = re.sub(r"\s+", " ", "".join(title_el.itertext())).strip() \
            if title_el is not None else section_display

        text = _extract_section_full_text(section)
        if not text.strip():
            continue

        # Build a unique chunk_id; most codes appear once, but guard against duplicates
        seen_codes[section_code] = seen_codes.get(section_code, 0) + 1
        idx = seen_codes[section_code]
        suffix = f"/{idx}" if idx > 1 else ""
        chunk_id = f"{doc_id}/{section_code}{suffix}"

        chunks.append(Chunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            section_code=section_code,
            section_title=title,
            text=text,
            is_boxed_warning=(section_code == BOXED_WARNING_CODE),
            is_contraindication=(section_code == CONTRAINDICATION_CODE),
        ))

    logger.info("Parsed %d chunks from %s", len(chunks), xml_path.name)
    return chunks
