"""
Product detection: identify which known drugs are mentioned in a free-text query.

Used to auto-populate the product selection in the UI and to drive multi-product
retrieval when a query spans more than one drug.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Pharmaceutical salt/form suffixes — present in generic names but meaningless for matching
_SALT_SUFFIXES = frozenset([
    "sodium", "calcium", "citrate", "hydrochloride", "sulfate", "acetate",
    "phosphate", "maleate", "tartrate", "chloride", "bromide", "fumarate",
    "succinate", "oxide", "nitrate", "gluconate", "mesylate", "tosylate",
])


def detect_products(
    query: str,
    known_products: list[str],
    brand_map: dict[str, list[str]] | None = None,
) -> list[str]:
    """
    Return the subset of known_products that are mentioned in query.

    Matching rules (applied in order; first match wins for each product):
    1. Full generic name as a substring (case-insensitive).
    2. Any word from the generic name that is ≥5 chars and not a salt suffix.
    3. Any brand name as a full substring (case-insensitive), if brand_map provided.

    Args:
        query:          Free-text query from the user.
        known_products: List of generic names (from drugs.yaml).
        brand_map:      Optional {generic_name: [brand_name, ...]} from drugs.yaml.

    Returns:
        Ordered list of matched generic names (preserves known_products order).
    """
    query_lower = query.lower()
    found: list[str] = []

    for product in known_products:
        product_lower = product.lower()

        # Rule 1: full generic name substring
        if product_lower in query_lower:
            found.append(product)
            continue

        # Rule 2: meaningful stem words (≥5 chars, not a salt suffix)
        stems = [
            w for w in product_lower.split()
            if len(w) >= 5 and w not in _SALT_SUFFIXES
        ]
        if stems and any(w in query_lower for w in stems):
            found.append(product)
            continue

        # Rule 3: brand names
        if brand_map:
            for brand in brand_map.get(product, []):
                if brand.lower() in query_lower:
                    found.append(product)
                    break

    if found:
        logger.debug("Detected products in query: %s", found)
    return found
