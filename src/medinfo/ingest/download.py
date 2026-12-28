"""
Download SPL XML from DailyMed and label metadata from openFDA.

Strategy (revised 2026-12-28):
  1. Search DailyMed by brand name → returns set_id reliably.
  2. Fall back to DailyMed search by generic name if brand not found.
  3. Download the SPL ZIP from DailyMed getFile.cfm?setid={}&type=zip.
  4. Extract the XML and save to data/raw/dailymed/{generic_name}/.
  5. Fetch openFDA metadata (effective_time, version) for the set_id if available.

openFDA application_number search is unreliable for older NDA numbers,
so DailyMed search is used as the authoritative source of set_ids.

Verified against live APIs on 2026-12-28:
  - DailyMed search:   https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json
  - DailyMed download: https://dailymed.nlm.nih.gov/dailymed/getFile.cfm?setid={}&type=zip
  - openFDA label:     https://api.fda.gov/drug/label.json
"""
from __future__ import annotations

import io
import json
import logging
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"
DAILYMED_DOWNLOAD_URL = "https://dailymed.nlm.nih.gov/dailymed/getFile.cfm"
DAILYMED_SEARCH_URL = "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json"

_HEADERS = {"User-Agent": "medinfo-assistant/0.1 (prototype; research use)"}
_RATE_LIMIT_SLEEP = 0.5   # seconds between requests to be polite to public APIs


def _get(url: str, params: Optional[dict] = None, retries: int = 3) -> bytes:
    """HTTP GET with retry and rate limiting."""
    if params:
        from urllib.parse import urlencode
        url = f"{url}?{urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=_HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except urllib.error.URLError as e:
            if attempt == retries - 1:
                raise
            logger.warning("Attempt %d failed for %s: %s", attempt + 1, url, e)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to fetch {url}")


def find_set_id_via_dailymed(
    brand_names: list[str],
    generic_name: str,
) -> Optional[str]:
    """
    Search DailyMed for the first matching SPL set_id.
    Tries each brand name, then falls back to generic name.
    Returns the set_id string or None.
    """
    search_terms = list(brand_names) + [generic_name]
    for term in search_terms:
        try:
            raw = _get(DAILYMED_SEARCH_URL, params={"drug_name": term, "limit": 5})
            data = json.loads(raw)
            results = data.get("data", [])
            if results:
                set_id = results[0].get("setid")
                if set_id:
                    logger.info("Found set_id %s via DailyMed search for '%s'", set_id, term)
                    return set_id
        except Exception as e:
            logger.warning("DailyMed search failed for '%s': %s", term, e)
        time.sleep(_RATE_LIMIT_SLEEP)

    logger.error("No set_id found in DailyMed for %s / %s", brand_names, generic_name)
    return None


def download_spl_zip(set_id: str, dest_dir: Path) -> Path:
    """
    Download the SPL ZIP from DailyMed getFile.cfm and extract the XML.
    Returns the path to the extracted XML file.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    xml_dest = dest_dir / f"{set_id}.xml"

    if xml_dest.exists():
        logger.info("SPL XML already exists, skipping download: %s", xml_dest)
        return xml_dest

    logger.info("Downloading SPL ZIP for set_id=%s", set_id)
    raw = _get(DAILYMED_DOWNLOAD_URL, params={"setid": set_id, "type": "zip"})

    if not raw[:2] == b"PK":
        raise ValueError(f"Downloaded content for {set_id} is not a ZIP file (got HTML or error page)")

    zf = zipfile.ZipFile(io.BytesIO(raw))
    # The ZIP contains {uuid}.xml plus product images — extract only the primary XML
    xml_names = [n for n in zf.namelist() if n.endswith(".xml") and "cfr" not in n]
    if not xml_names:
        raise ValueError(f"No XML found in ZIP for set_id={set_id}")

    xml_bytes = zf.read(xml_names[0])
    xml_dest.write_bytes(xml_bytes)
    logger.info("Saved SPL XML: %s (%d bytes)", xml_dest, len(xml_bytes))
    return xml_dest


def fetch_openfda_metadata(set_id: str) -> Optional[dict]:
    """Return openFDA label metadata (effective_time, version, etc.) for a known set_id."""
    try:
        raw = _get(OPENFDA_LABEL_URL, params={"search": f'set_id:"{set_id}"', "limit": 1})
        data = json.loads(raw)
        results = data.get("results", [])
        return results[0] if results else None
    except Exception as e:
        logger.warning("openFDA metadata fetch failed for set_id=%s: %s", set_id, e)
        return None


def download_drug(
    generic_name: str,
    raw_dir: Path,
    nda: Optional[str] = None,
    bla: Optional[str] = None,
    brand_names: Optional[list[str]] = None,
) -> Optional[dict]:
    """
    Full download flow for one drug:
      1. Find the set_id via DailyMed search (by brand name, then generic name).
      2. Download the SPL ZIP from DailyMed.
      3. Enrich with openFDA metadata (effective_time, version).
      4. Return a metadata dict for use by build_registry.py.
    """
    logger.info("--- Downloading %s ---", generic_name)
    time.sleep(_RATE_LIMIT_SLEEP)

    brands = brand_names or []
    set_id = find_set_id_via_dailymed(brands, generic_name)
    if not set_id:
        return None

    dest_dir = raw_dir / "dailymed" / generic_name
    try:
        time.sleep(_RATE_LIMIT_SLEEP)
        xml_path = download_spl_zip(set_id, dest_dir)
    except Exception as e:
        logger.error("SPL download failed for %s (set_id=%s): %s", generic_name, set_id, e)
        return None

    # Enrich with openFDA metadata if available (non-fatal if it fails)
    time.sleep(_RATE_LIMIT_SLEEP)
    openfda_record = fetch_openfda_metadata(set_id)
    effective_time = ""
    version = "1"
    app_numbers: list[str] = []
    if openfda_record:
        effective_time = openfda_record.get("effective_time", "")
        version = openfda_record.get("version", "1")
        app_numbers = openfda_record.get("openfda", {}).get("application_number", [])

    return {
        "generic_name": generic_name,
        "set_id": set_id,
        "version": version,
        "effective_date": effective_time,   # "YYYYMMDD" string from openFDA
        "source_url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}",
        "brand_names": brands,
        "application_numbers": app_numbers,
        "xml_path": str(xml_path),
    }
