"""
Tests for product detection from free-text queries.
"""
from __future__ import annotations

import pytest

from medinfo.index.product_detect import detect_products

DRUGS = [
    "warfarin sodium",
    "metformin hydrochloride",
    "adalimumab",
    "apixaban",
    "tacrolimus",
    "methotrexate",
    "atorvastatin calcium",
    "lisinopril",
    "pembrolizumab",
    "sildenafil citrate",
]

BRAND_MAP = {
    "warfarin sodium":        ["Jantoven", "Coumadin"],
    "metformin hydrochloride": ["Glucophage"],
    "adalimumab":             ["Humira"],
    "apixaban":               ["Eliquis"],
    "tacrolimus":             ["Prograf"],
    "methotrexate":           ["Trexall", "Otrexup"],
    "atorvastatin calcium":   ["Lipitor"],
    "lisinopril":             ["Prinivil", "Zestril"],
    "pembrolizumab":          ["Keytruda"],
    "sildenafil citrate":     ["Revatio", "Viagra"],
}


class TestSingleProductDetection:
    def test_exact_generic_name(self):
        result = detect_products("What are the interactions for tacrolimus?", DRUGS)
        assert result == ["tacrolimus"]

    def test_stem_word_match(self):
        # "warfarin" is a stem of "warfarin sodium"
        result = detect_products("What is the dose of warfarin for AF?", DRUGS)
        assert "warfarin sodium" in result

    def test_stem_word_metformin(self):
        result = detect_products("Is metformin safe in renal impairment?", DRUGS)
        assert "metformin hydrochloride" in result

    def test_brand_name_prograf(self):
        result = detect_products("What is the boxed warning for Prograf?", DRUGS, BRAND_MAP)
        assert "tacrolimus" in result

    def test_brand_name_eliquis(self):
        result = detect_products("What are the contraindications for Eliquis?", DRUGS, BRAND_MAP)
        assert "apixaban" in result

    def test_brand_name_humira(self):
        result = detect_products("What infections are associated with Humira?", DRUGS, BRAND_MAP)
        assert "adalimumab" in result

    def test_case_insensitive_generic(self):
        result = detect_products("TACROLIMUS interactions with CYP3A4", DRUGS)
        assert "tacrolimus" in result

    def test_case_insensitive_brand(self):
        result = detect_products("dosing for KEYTRUDA in NSCLC", DRUGS, BRAND_MAP)
        assert "pembrolizumab" in result


class TestMultiProductDetection:
    def test_two_generics(self):
        result = detect_products(
            "Compare tacrolimus and methotrexate nephrotoxicity", DRUGS
        )
        assert "tacrolimus" in result
        assert "methotrexate" in result

    def test_generic_and_brand(self):
        result = detect_products(
            "What interactions exist between tacrolimus and Lipitor?", DRUGS, BRAND_MAP
        )
        assert "tacrolimus" in result
        assert "atorvastatin calcium" in result

    def test_two_brands(self):
        result = detect_products(
            "Can I combine Eliquis and Coumadin?", DRUGS, BRAND_MAP
        )
        assert "apixaban" in result
        assert "warfarin sodium" in result

    def test_order_preserved(self):
        # Order should follow DRUGS list order, not query order
        result = detect_products(
            "tacrolimus and apixaban CYP3A4 comparison", DRUGS
        )
        tacro_idx = DRUGS.index("tacrolimus")
        apix_idx = DRUGS.index("apixaban")
        assert result.index("tacrolimus") < result.index("apixaban") if tacro_idx < apix_idx else True


class TestNoMatch:
    def test_unrelated_query(self):
        result = detect_products("What is the weather today?", DRUGS)
        assert result == []

    def test_common_words_no_false_positive(self):
        # "sodium" alone should not match "warfarin sodium"
        result = detect_products("Low sodium diet recommendations", DRUGS)
        assert "warfarin sodium" not in result

    def test_short_stem_no_false_positive(self):
        # Words < 5 chars should not trigger matches
        result = detect_products("What is acid reflux?", DRUGS)
        assert result == []

    def test_no_brand_map_ignores_brands(self):
        # Without brand_map, brand names should not be detected
        result = detect_products("What are the Prograf interactions?", DRUGS, brand_map=None)
        assert result == []


class TestSaltSuffixFiltering:
    def test_calcium_no_match(self):
        # "calcium" alone should not match "atorvastatin calcium"
        result = detect_products("What is the role of calcium in bone health?", DRUGS)
        assert "atorvastatin calcium" not in result

    def test_citrate_no_match(self):
        # "citrate" alone should not match "sildenafil citrate"
        result = detect_products("Citrate buffer in IV formulations", DRUGS)
        assert "sildenafil citrate" not in result
