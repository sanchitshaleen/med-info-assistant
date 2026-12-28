"""
Milestone 1 acceptance tests.

Unit tests use a synthetic minimal SPL XML fixture (no network).
Integration tests are marked with @pytest.mark.integration and require
a live DailyMed connection + local data/raw/ downloads.

Run unit tests only (fast, offline):
    pytest tests/test_milestone1.py -v

Run all tests including integration (needs network + disk space):
    pytest tests/test_milestone1.py -v -m integration
"""
from __future__ import annotations

import sys
import textwrap
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from medinfo.index.store import Store
from medinfo.ingest.parse_spl import (
    BOXED_WARNING_CODE,
    CONTRAINDICATION_CODE,
    _extract_section_full_text,
    _list_to_text,
    _table_to_text,
    parse_spl,
)
from medinfo.models import (
    Audience,
    Chunk,
    DocumentRegistry,
    DocumentStatus,
    DocType,
    Jurisdiction,
)

# ---------------------------------------------------------------------------
# Synthetic SPL XML fixture
# ---------------------------------------------------------------------------

_SPL_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<document xmlns="urn:hl7-org:v3">
  <structuredBody>
    <component>
      <section>
        <code code="34066-1" displayName="BOXED WARNING SECTION"/>
        <title>BOXED WARNING</title>
        <text>
          <paragraph>Serious cardiovascular events risk.</paragraph>
        </text>
      </section>
    </component>
    <component>
      <section>
        <code code="34070-3" displayName="CONTRAINDICATIONS SECTION"/>
        <title>CONTRAINDICATIONS</title>
        <text>
          <paragraph>Do not use in patients with known hypersensitivity.</paragraph>
          <list>
            <item>Active bleeding</item>
            <item>Severe hepatic impairment</item>
          </list>
        </text>
      </section>
    </component>
    <component>
      <section>
        <code code="34068-7" displayName="DOSAGE &amp; ADMINISTRATION SECTION"/>
        <title>DOSAGE AND ADMINISTRATION</title>
        <text>
          <paragraph>Recommended dose: 10 mg once daily.</paragraph>
        </text>
        <component>
          <section>
            <code code="42229-5" displayName="SPL UNCLASSIFIED SECTION"/>
            <title>Renal Impairment</title>
            <text>
              <paragraph>Reduce dose to 5 mg in patients with CrCl &lt; 30 mL/min.</paragraph>
              <table>
                <thead>
                  <tr><th>CrCl (mL/min)</th><th>Dose</th></tr>
                </thead>
                <tbody>
                  <tr><td>≥30</td><td>10 mg</td></tr>
                  <tr><td>&lt;30</td><td>5 mg</td></tr>
                </tbody>
              </table>
            </text>
          </section>
        </component>
      </section>
    </component>
    <component>
      <section>
        <code code="48780-1" displayName="SPL PRODUCT DATA ELEMENTS SECTION"/>
        <title>PRODUCT DATA</title>
        <text><paragraph>NDC 00000-000-00</paragraph></text>
      </section>
    </component>
    <component>
      <section>
        <code code="34066-1" displayName="BOXED WARNING SECTION"/>
        <title>BOXED WARNING DUPLICATE</title>
        <text><paragraph>Second boxed warning.</paragraph></text>
      </section>
    </component>
  </structuredBody>
</document>
"""


@pytest.fixture(scope="module")
def synthetic_xml(tmp_path_factory: pytest.TempPathFactory) -> Path:
    p = tmp_path_factory.mktemp("spl") / "test_drug.xml"
    p.write_text(_SPL_XML)
    return p


# ---------------------------------------------------------------------------
# parse_spl unit tests
# ---------------------------------------------------------------------------

class TestParseSpl:
    DOC_ID = "testdrug_US_fixture"

    def test_skips_product_data_section(self, synthetic_xml: Path):
        chunks = parse_spl(synthetic_xml, self.DOC_ID)
        codes = [c.section_code for c in chunks]
        assert "48780-1" not in codes, "Product data section must be skipped"

    def test_boxed_warning_flagged(self, synthetic_xml: Path):
        chunks = parse_spl(synthetic_xml, self.DOC_ID)
        bw = [c for c in chunks if c.section_code == BOXED_WARNING_CODE]
        assert len(bw) >= 1, "Boxed warning chunk must be present"
        assert all(c.is_boxed_warning for c in bw), "All 34066-1 chunks must have is_boxed_warning=True"

    def test_contraindication_flagged(self, synthetic_xml: Path):
        chunks = parse_spl(synthetic_xml, self.DOC_ID)
        ci = [c for c in chunks if c.section_code == CONTRAINDICATION_CODE]
        assert len(ci) == 1
        assert ci[0].is_contraindication is True

    def test_non_safety_section_not_flagged(self, synthetic_xml: Path):
        chunks = parse_spl(synthetic_xml, self.DOC_ID)
        dosing = [c for c in chunks if c.section_code == "34068-7"]
        assert len(dosing) == 1
        assert dosing[0].is_boxed_warning is False
        assert dosing[0].is_contraindication is False

    def test_subsection_text_rolled_into_parent(self, synthetic_xml: Path):
        chunks = parse_spl(synthetic_xml, self.DOC_ID)
        dosing = [c for c in chunks if c.section_code == "34068-7"][0]
        # Sub-section heading and table content must appear in parent chunk
        assert "Renal Impairment" in dosing.text
        assert "5 mg" in dosing.text, "Sub-section table row must be in parent chunk text"

    def test_duplicate_code_gets_unique_chunk_id(self, synthetic_xml: Path):
        chunks = parse_spl(synthetic_xml, self.DOC_ID)
        chunk_ids = [c.chunk_id for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids)), "chunk_ids must be unique"

    def test_duplicate_code_suffix(self, synthetic_xml: Path):
        chunks = parse_spl(synthetic_xml, self.DOC_ID)
        bw_ids = [c.chunk_id for c in chunks if c.section_code == BOXED_WARNING_CODE]
        assert len(bw_ids) == 2, "Both boxed warning sections should produce chunks"
        assert any("/2" in cid for cid in bw_ids), "Second occurrence must have /2 suffix"

    def test_all_chunks_have_doc_id(self, synthetic_xml: Path):
        chunks = parse_spl(synthetic_xml, self.DOC_ID)
        for c in chunks:
            assert c.doc_id == self.DOC_ID

    def test_no_empty_text_chunks(self, synthetic_xml: Path):
        chunks = parse_spl(synthetic_xml, self.DOC_ID)
        for c in chunks:
            assert c.text.strip(), f"Chunk {c.chunk_id} has empty text"


# ---------------------------------------------------------------------------
# Table and list extraction helpers
# ---------------------------------------------------------------------------

class TestTextExtraction:
    NS = "urn:hl7-org:v3"

    def _parse_xml(self, xml_str: str) -> ET.Element:
        return ET.fromstring(textwrap.dedent(xml_str))

    def test_table_to_text_produces_markdown(self):
        xml = f"""<table xmlns="{self.NS}">
          <thead><tr><th>Drug</th><th>Dose</th></tr></thead>
          <tbody>
            <tr><td>Warfarin</td><td>5 mg</td></tr>
            <tr><td>Metformin</td><td>500 mg</td></tr>
          </tbody>
        </table>"""
        el = self._parse_xml(xml)
        result = _table_to_text(el)
        assert "Drug" in result
        assert "Warfarin" in result
        assert "|" in result, "Should use pipe-separated Markdown table format"
        assert "---" in result, "Should have separator row after header"

    def test_list_to_text_produces_bullets(self):
        xml = f"""<list xmlns="{self.NS}">
          <item>Active bleeding</item>
          <item>Hepatic impairment</item>
        </list>"""
        el = self._parse_xml(xml)
        result = _list_to_text(el)
        assert "• Active bleeding" in result
        assert "• Hepatic impairment" in result


# ---------------------------------------------------------------------------
# Store unit tests
# ---------------------------------------------------------------------------

class TestStore:
    def _make_doc(self, doc_id: str = "testdrug_US_abc123") -> DocumentRegistry:
        return DocumentRegistry(
            doc_id=doc_id,
            product="testdrug",
            jurisdiction=Jurisdiction.US,
            version="20240101",
            effective_date=date(2024, 1, 1),
            superseded_by=None,
            audience=Audience.HCP,
            status=DocumentStatus.CURRENT,
            doc_type=DocType.LABEL,
            synthetic=False,
            source_url="https://dailymed.nlm.nih.gov/example",
            raw_path="/tmp/test.xml",
        )

    def _make_chunk(self, doc_id: str, section_code: str = "34066-1", idx: int = 1) -> Chunk:
        return Chunk(
            chunk_id=f"{doc_id}/{section_code}/{idx}",
            doc_id=doc_id,
            section_code=section_code,
            section_title="Boxed Warning",
            text="Serious risk of cardiovascular events.",
            is_boxed_warning=(section_code == "34066-1"),
            is_contraindication=(section_code == "34070-3"),
        )

    def test_create_schema(self, db_path: Path):
        with Store(db_path) as store:
            store.create_schema()
        # Re-open to confirm tables persist
        with Store(db_path) as store:
            rows = store.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            names = {r[0] for r in rows}
            assert "document_registry" in names
            assert "chunks" in names
            assert "audit_log" in names

    def test_upsert_and_get_document(self, db_path: Path):
        doc = self._make_doc()
        with Store(db_path) as store:
            store.create_schema()
            store.upsert_document(doc)
            row = store.get_current_doc("testdrug", "US")
        assert row is not None
        assert row["doc_id"] == doc.doc_id
        assert row["version"] == "20240101"

    def test_insert_chunks_and_retrieve(self, db_path: Path):
        doc = self._make_doc("testdrug2_US_def456")
        chunks = [
            self._make_chunk(doc.doc_id, "34066-1"),
            self._make_chunk(doc.doc_id, "34070-3"),
            self._make_chunk(doc.doc_id, "34068-7"),
        ]
        with Store(db_path) as store:
            store.create_schema()
            store.upsert_document(doc)
            store.insert_chunks(chunks)
            retrieved = store.get_chunks_for_doc(doc.doc_id)
        assert len(retrieved) == 3
        codes = {r["section_code"] for r in retrieved}
        assert "34066-1" in codes
        assert "34070-3" in codes

    def test_fts5_keyword_search(self, db_path: Path):
        doc_id = "testdrug3_US_ghi789"
        doc = self._make_doc(doc_id)
        doc = doc.model_copy(update={"doc_id": doc_id, "product": "testdrug3"})
        chunks = [
            Chunk(
                chunk_id=f"{doc_id}/34066-1",
                doc_id=doc_id,
                section_code="34066-1",
                section_title="Boxed Warning",
                text="Patients taking warfarin have increased bleeding risk.",
                is_boxed_warning=True,
                is_contraindication=False,
            ),
            Chunk(
                chunk_id=f"{doc_id}/34068-7",
                doc_id=doc_id,
                section_code="34068-7",
                section_title="Dosage and Administration",
                text="Administer 5 mg once daily with food.",
                is_boxed_warning=False,
                is_contraindication=False,
            ),
        ]
        with Store(db_path) as store:
            store.create_schema()
            store.upsert_document(doc)
            store.insert_chunks(chunks)
            results = store.keyword_search("bleeding risk", "testdrug3", "US")
        assert len(results) >= 1
        assert results[0]["chunk_id"] == f"{doc_id}/34066-1"

    def test_insert_chunk_idempotent(self, db_path: Path):
        """INSERT OR IGNORE means re-inserting the same chunk_id is safe."""
        doc_id = "testdrug4_US_jkl012"
        doc = self._make_doc(doc_id)
        doc = doc.model_copy(update={"doc_id": doc_id, "product": "testdrug4"})
        chunk = self._make_chunk(doc_id)
        with Store(db_path) as store:
            store.create_schema()
            store.upsert_document(doc)
            store.insert_chunks([chunk, chunk])  # duplicate — should not raise
            count = store.conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE doc_id=?", (doc_id,)
            ).fetchone()[0]
        assert count == 1, "Duplicate chunk_id must be ignored, not inserted twice"

    def test_section_counts_report(self, db_path: Path):
        report = []
        with Store(db_path) as store:
            store.create_schema()
            report = store.section_counts_report()
        assert isinstance(report, list)
        for row in report:
            assert "product" in row
            assert "chunk_count" in row
