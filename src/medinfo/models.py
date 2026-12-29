"""
Pydantic models — the stable contract between all pipeline modules.
Keep field names and types stable; add fields with Optional defaults only.
"""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Jurisdiction(str, Enum):
    US = "US"
    EU = "EU"


class Audience(str, Enum):
    HCP = "hcp"
    INTERNAL = "internal"


class DocumentStatus(str, Enum):
    CURRENT = "current"
    SUPERSEDED = "superseded"
    DRAFT = "draft"


class DocType(str, Enum):
    LABEL = "label"
    EPAR = "epar"
    SRL = "srl"
    LITERATURE = "literature"


class InquiryIntent(str, Enum):
    ON_LABEL = "on_label"
    OFF_LABEL = "off_label"
    OUT_OF_SCOPE = "out_of_scope"


class RequesterType(str, Enum):
    HCP = "hcp"
    CONSUMER = "consumer"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Core data models
# ---------------------------------------------------------------------------

class DocumentRegistry(BaseModel):
    doc_id: str                             # "{set_id}:v{version_number}"
    product: str                            # generic name matching drugs.yaml
    jurisdiction: str                       # "US", "EU", or ISO country code
    version: str                            # label version number or revision date string
    effective_date: date
    superseded_by: Optional[str] = None     # doc_id of the successor, if any
    audience: Audience
    status: DocumentStatus
    doc_type: DocType
    synthetic: bool = False
    source_url: Optional[str] = None
    raw_path: Optional[str] = None          # relative path to raw XML in data/raw/


class Chunk(BaseModel):
    chunk_id: str                           # "{doc_id}/{section_code}"
    doc_id: str
    section_code: str                       # LOINC code from the SPL spec
    section_title: str
    text: str                               # full section text; tables kept whole
    is_boxed_warning: bool = False
    is_contraindication: bool = False
    # embedding stored separately in the DB (added in Milestone 2)


class UserProfile(BaseModel):
    user_id: str
    role: str                               # mi_specialist | msl | field_medical
    country: str                            # ISO country code
    products_covered: List[str]             # list of generic names
    synthetic: bool = True


class Inquiry(BaseModel):
    inquiry_id: str
    user_id: str
    received_at: str                        # ISO 8601 timestamp
    text: str
    requester_type: RequesterType
    unsolicited: bool
    product: str = ""                       # primary drug name (matches document_registry.product)
    products: List[str] = Field(default_factory=list)  # multi-product override; empty = use product
    jurisdiction: str = "US"               # "US" or "EU"
    ae_flag: bool = False
    ae_ticket_id: Optional[str] = None
    intent: Optional[InquiryIntent] = None


class AuditRecord(BaseModel):
    inquiry_id: str
    user_id: str
    jurisdiction: str
    doc_ids_versions: List[str]             # doc_ids of all retrieved documents
    chunk_ids_scores: List[Dict[str, Any]]  # [{"chunk_id": ..., "score": ...}]
    prompt_version: str
    model_name: str
    embedding_model: str
    index_version: str
    raw_answer: str
    final_answer: str
    guardrail_results: Dict[str, Any]       # {"citations": "pass", "verbatim": "fail", ...}
    ae_flagged: bool
    pv_ticket_id: Optional[str]
    ts_received: str
    ts_answered: str
