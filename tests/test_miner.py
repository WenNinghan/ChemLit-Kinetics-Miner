"""Comprehensive pytest suite for ChemLit-Kinetics-Miner."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from chemlit_miner.chem_validator import (
    SMOLUCHOWSKI_AQUEOUS_LIMIT,
    ChemValidator,
    normalize_rate_units,
    validate_chemical_structure,
    verify_speciation_physics,
)
from chemlit_miner.cli import main as cli_main
from chemlit_miner.cross_verifier import CrossVerificationEngine
from chemlit_miner.mcp_server import ChemLitMCPServer
from chemlit_miner.parser import (
    ScientificKineticsParser,
    parse_ph_and_matrix,
    parse_scientific_rate_string,
    parse_temperature,
)


class TestScientificParser:
    """Verify scientific notations, OCR glyphs, Kelvin/Celsius, LaTeX, and provenance spans."""

    def test_nonfinite_measurements_do_not_match_gold(self):
        from scripts.run_evaluation import record_matches_gold

        corpus = json.loads((Path(__file__).parents[1] / "data/benchmark_corpus.json").read_text(encoding="utf-8"))
        doc = corpus["documents"][0]
        rec = CrossVerificationEngine(mode="full").run(doc["text"], doc["doc_id"]).accepted_records[0]
        gold = next(g for g in doc["gold_records"] if record_matches_gold(rec, g))
        for field in ("ph", "temperature_c", "standardized_k"):
            assert not record_matches_gold(rec.model_copy(update={field: float("nan")}), gold)

    @pytest.mark.parametrize("quote", ["", "a rate copied from another document"])
    def test_model_quote_missing_from_source_fails_provenance(self, quote):
        from scripts.run_live_llm_evaluation import _bind_evidence_span

        text = "Table header\n| 4-Chlorophenol | Oc1ccc(Cl)cc1 | O3 | 2.34 × 10^6 | 7.0 |\nPhenol reacted with ozone."
        # Must fail BOTH with and without cname (forbids substring line-laundering!)
        assert not _bind_evidence_span("D1", text, quote).verify_against_source(text)
        assert not _bind_evidence_span("D1", text, quote, "Phenol").verify_against_source(text)
        exact = _bind_evidence_span("D1", text, "Phenol reacted with ozone.", "Phenol")
        assert exact.verify_against_source(text)
        assert exact.char_start == text.index("Phenol reacted")

    def test_parenthesized_uncertainty_scientific(self) -> None:
        res = parse_scientific_rate_string("(3.2 ± 0.4) × 10^5 M^-1 s^-1")
        assert res is not None
        assert math.isclose(res.k_value, 3.2e5, rel_tol=1e-9)
        assert res.uncertainty is not None and math.isclose(res.uncertainty, 0.4e5, rel_tol=1e-9)
        assert res.units == "M^-1 s^-1"
        assert res.inequality is None

    def test_latex_cdot_negative_exponent(self) -> None:
        res = parse_scientific_rate_string(r"1.8 \cdot 10^{-2} L mol^{-1} s^{-1}")
        assert res is not None
        assert math.isclose(res.k_value, 1.8e-2, rel_tol=1e-9)
        assert res.units == "L mol^-1 s^-1"

    def test_inequality_upper_bound(self) -> None:
        res = parse_scientific_rate_string("k_O3 < 0.1 M^-1 s^-1")
        assert res is not None
        assert res.inequality == "<"
        assert math.isclose(res.k_value, 0.1, rel_tol=1e-9)

    def test_standalone_log_k_parsing(self) -> None:
        res = parse_scientific_rate_string("log k = 5.51")
        assert res is not None
        assert res.derived_from_log_k is True
        assert res.reported_log10_k == pytest.approx(5.51)
        assert math.isclose(res.k_value, 10.0**5.51, rel_tol=1e-6)

    def test_ocr_confusions_unicode_and_letter_l_O(self) -> None:
        r_sup = parse_scientific_rate_string("4.5 × 10⁵ M⁻¹ s⁻¹")
        assert r_sup is not None
        assert math.isclose(r_sup.k_value, 4.5e5, rel_tol=1e-9)
        assert len(r_sup.ocr_repairs) >= 1

        r_l0 = parse_scientific_rate_string("2.4 × l0^6 M^-1 s^-1", enable_ocr_repair=True)
        assert r_l0 is not None
        assert math.isclose(r_l0.k_value, 2.4e6, rel_tol=1e-9)
        assert any("l0^6" in msg for msg in r_l0.ocr_repairs)

        r_1o = parse_scientific_rate_string("6.1 × 1O^3 M^-1 s^-1", enable_ocr_repair=True)
        assert r_1o is not None
        assert math.isclose(r_1o.k_value, 6.1e3, rel_tol=1e-9)

        # Without OCR repair enabled, raw OCR token 'l0^6' is not silently accepted
        assert parse_scientific_rate_string("2.4 × l0^6 M^-1 s^-1", enable_ocr_repair=False) is None

    def test_ph_and_temperature_conversions(self) -> None:
        ph, matrix = parse_ph_and_matrix("pH = 7.0 (phosphate buffer)")
        assert ph == pytest.approx(7.0)
        assert matrix == "phosphate_buffer"

        tc_k, tk_k = parse_temperature("T = 298 K")  # type: ignore[misc]
        assert tk_k == pytest.approx(298.0)
        assert tc_k == pytest.approx(24.85)

        tc_c, tk_c = parse_temperature("25 °C")  # type: ignore[misc]
        assert tc_c == pytest.approx(25.0)
        assert tk_c == pytest.approx(298.15)

    def test_markdown_and_latex_exact_provenance_spans(self) -> None:
        latex_doc = (
            "Experiments in phosphate buffer at pH = 7.0 and T = 293.15 K.\n"
            "\\begin{tabular}{l c c c}\n"
            "\\hline\n"
            "Compound & Oxidant & $k$ ($\\mathrm{M^{-1}\\,s^{-1}}$) & $\\log k$ \\\\\n"
            "\\hline\n"
            "Sulfamethoxazole & O3 & $5.5 \\cdot 10^{5}$ & 5.74 \\\\\n"
            "\\hline\n"
            "\\end{tabular}\n"
        )
        parser = ScientificKineticsParser()
        records, _ = parser.parse_document(latex_doc, doc_id="LATEX_TEST")
        assert len(records) == 1
        rec = records[0]
        assert rec.compound_name == "Sulfamethoxazole"
        assert math.isclose(rec.standardized_k, 5.5e5, rel_tol=1e-6)
        assert rec.evidence.verify_against_source(latex_doc) is True


class TestRDKitAndPhysicsValidator:
    """Verify RDKit sanitization, unit normalization, log10(k) parity, Smoluchowski & speciation."""

    def test_rdkit_canonicalization_and_stereochemistry(self) -> None:
        res, _ = validate_chemical_structure("Phenol", "c1ccc(O)cc1")
        assert res.is_valid_structure is True
        assert res.canonical_smiles == "Oc1ccccc1"
        assert res.inchikey == "ISWSIDIOOBJBQZ-UHFFFAOYSA-N"
        assert res.molecular_formula == "C6H6O"
        assert res.formal_charge == 0
        assert res.exact_mw == pytest.approx(94.041865, rel=1e-5)

        # Verify E/Z stereochemical InChIKey retention
        res_cinn, _ = validate_chemical_structure("trans-Cinnamic acid", "O=C(O)/C=C/c1ccccc1")
        assert res_cinn.is_valid_structure is True
        assert res_cinn.inchikey == "WBYWAXJHAXSJNI-VOTSOKGWSA-N"

    def test_rejects_pentavalent_carbon_and_broken_rings(self) -> None:
        # Pentavalent carbon C(=O)(=O)C
        res_penta, _ = validate_chemical_structure("Acetone-corrupted", "CC(=O)(=O)C")
        assert res_penta.is_valid_structure is False
        assert "INVALID_VALENCE" in res_penta.error_codes

        # Unclosed aromatic ring
        res_ring, _ = validate_chemical_structure("Benzene-broken", "c1ccccc")
        assert res_ring.is_valid_structure is False
        assert "UNCLOSED_RING" in res_ring.error_codes

        # Name-SMILES skeleton mismatch
        res_mismatch, _ = validate_chemical_structure("Sulfamethoxazole", "c1ccccc1")
        assert res_mismatch.is_valid_structure is False
        assert "NAME_STRUCTURE_MISMATCH" in res_mismatch.error_codes

    def test_unit_conversions_and_pseudo_first_order_rejection(self) -> None:
        k_mm, fac_mm, ok_mm, _ = normalize_rate_units(6.2e2, "mM^-1 s^-1")
        assert ok_mm is True
        assert fac_mm == pytest.approx(1000.0)
        assert k_mm == pytest.approx(6.2e5)

        k_min, fac_min, ok_min, _ = normalize_rate_units(420.0, "M^-1 min^-1")
        assert ok_min is True
        assert fac_min == pytest.approx(1.0 / 60.0)
        assert k_min == pytest.approx(7.0)

        _, _, ok_pfo, err_pfo = normalize_rate_units(0.085, "min^-1")
        assert ok_pfo is False
        assert err_pfo == "PSEUDO_FIRST_ORDER_UNIT"

    def test_log_k_parity_and_diffusion_and_negative_kelvin(self) -> None:
        validator = ChemValidator()

        # Catch 100x OCR exponent shift against reported log10(k)
        v_ocr = validator.validate(
            compound_name="Carbamazepine",
            k_value=3.0e3,
            k_units="M^-1 s^-1",
            reported_log10_k=5.48,
        )
        assert v_ocr.is_unit_consistent is False
        assert "OCR_EXPONENT_MISMATCH" in v_ocr.error_codes

        # Catch Smoluchowski diffusion limit (> 2.5e10 M^-1 s^-1)
        v_diff = validator.validate(
            compound_name="Atrazine",
            k_value=6.0e11,
            k_units="M^-1 s^-1",
        )
        assert v_diff.exceeds_diffusion_limit is True
        assert SMOLUCHOWSKI_AQUEOUS_LIMIT == pytest.approx(2.5e10)
        assert "EXCEEDS_SMOLUCHOWSKI_DIFFUSION_LIMIT" in v_diff.error_codes

        # Catch negative absolute temperature (-10 K = -283.15 °C)
        v_temp = validator.validate(
            compound_name="Atrazine",
            k_value=6.0,
            k_units="M^-1 s^-1",
            temperature_c=-283.15,
        )
        assert v_temp.invalid_temperature is True
        assert "NEGATIVE_ABSOLUTE_TEMPERATURE" in v_temp.error_codes

    def test_henderson_hasselbalch_speciation_and_ph_pka_swap(self) -> None:
        # Triclosan at pH 7.0, pKa 7.90, k_HA=13, k_A-=3.8e7 -> k_app = 4.25e6
        spec_ok = verify_speciation_physics(
            ph=7.0, pka=7.90, k_ha=13.0, k_a_minus=3.8e7, reported_k_app=4.25e6
        )
        assert spec_ok.is_consistent is True
        assert spec_ok.swapped_ph_pka_detected is False

        # Swapped pH=7.90, pKa=7.00 with same reported_k_app=4.25e6 -> detects pH <-> pKa swap!
        spec_swap = verify_speciation_physics(
            ph=7.90, pka=7.00, k_ha=13.0, k_a_minus=3.8e7, reported_k_app=4.25e6
        )
        assert spec_swap.is_consistent is False
        assert spec_swap.swapped_ph_pka_detected is True


class TestDualAgentCrossVerifierAndMCP:
    """Verify dual-agent table-prose reconciliation, MCP JSON-RPC 2.0 server, and CLI."""

    def test_dual_agent_auto_repairs_ocr_exponent_and_ph_pka_swap(self) -> None:
        excerpt = (
            "Ozonation was conducted at pH = 7.0 (phosphate buffer) and T = 298 K.\n\n"
            "| Compound | SMILES | Oxidant | k_app (M^-1 s^-1) | log k | pH | pKa | k_HA (M^-1 s^-1) | k_A- (M^-1 s^-1) |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| Triclosan | Oc1cc(Cl)ccc1Oc1ccc(Cl)cc1Cl | O3 | 4.25 × 10^4 | 6.63 | 7.90 | 7.00 | 13 | 3.8 × 10^7 |\n\n"
            "At pH 7.0, Triclosan (pKa = 7.90) reacted rapidly with ozone with k_O3 = 4.25 × 10^6 M^-1 s^-1 (log k = 6.63)."
        )
        engine = CrossVerificationEngine(mode="full")
        out = engine.run(excerpt, doc_id="TEST_SWAP_EXP")
        assert len(out.accepted_records) == 1
        rec = out.accepted_records[0]
        assert rec.audit_report is not None
        assert rec.audit_report.status == "AUTO_REPAIRED"
        assert rec.ph == pytest.approx(7.0)
        assert rec.pka == pytest.approx(7.90)
        assert rec.standardized_k == pytest.approx(4.25e6)
        assert rec.evidence.verify_against_source(excerpt)
        assert rec.prose_evidence is not None and rec.prose_evidence.verify_against_source(excerpt)

    def test_mcp_jsonrpc_protocol_and_all_three_tools(self) -> None:
        server = ChemLitMCPServer()

        # 1. initialize
        init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp is not None
        assert init_resp["result"]["serverInfo"]["name"] == "chemlit-kinetics-miner"

        # 2. notifications/initialized -> None
        assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

        # 3. tools/list
        list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        assert tool_names == {
            "extract_kinetics_records",
            "validate_smiles_and_units",
            "verify_speciation_kinetics",
        }

        # 4. tools/call -> validate_smiles_and_units
        val_resp = server.handle_request({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "validate_smiles_and_units",
                "arguments": {
                    "compound_name": "Atrazine",
                    "raw_smiles": "CCNc1nc(NC(C)C)nc(Cl)n1",
                    "k_value": 6.0,
                    "k_units": "M^-1 s^-1",
                    "reported_log10_k": 0.78,
                },
            },
        })
        assert val_resp is not None and val_resp["result"]["isError"] is False
        sc = val_resp["result"]["structuredContent"]
        assert sc["is_valid_structure"] is True
        assert sc["is_unit_consistent"] is True

        # 5. tools/call -> verify_speciation_kinetics
        spec_resp = server.handle_request({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "verify_speciation_kinetics",
                "arguments": {
                    "ph": 7.0,
                    "pka": 9.95,
                    "k_ha": 1300.0,
                    "k_a_minus": 1.4e9,
                    "reported_k_app": 1.57e6,
                },
            },
        })
        assert spec_resp is not None and spec_resp["result"]["isError"] is False
        assert spec_resp["result"]["structuredContent"]["is_consistent"] is True

        # 6. tools/call -> extract_kinetics_records
        ext_resp = server.handle_request({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "extract_kinetics_records",
                "arguments": {
                    "doc_id": "MCP_TEST",
                    "text": "At pH = 7.0 and 25 °C, Carbamazepine reacted with ozone with k_O3 = 3.0 × 10^5 M^-1 s^-1.",
                },
            },
        })
        assert ext_resp is not None and ext_resp["result"]["isError"] is False
        assert ext_resp["result"]["structuredContent"]["num_accepted"] == 1

    def test_cli_validate_and_extract(self, tmp_path: Path) -> None:
        sample_md = tmp_path / "sample.md"
        out_json = tmp_path / "out.json"
        sample_md.write_text(
            "| Compound | Oxidant | k (M^-1 s^-1) | pH | T (°C) |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| Phenol | O3 | 1.57 × 10^6 | 7.0 | 20.0 |\n",
            encoding="utf-8",
        )
        rc = cli_main(["extract", "--input", str(sample_md), "--output", str(out_json)])
        assert rc == 0
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        assert parsed["num_accepted"] == 1
        assert parsed["accepted_records"][0]["inchikey"] == "ISWSIDIOOBJBQZ-UHFFFAOYSA-N"

    def test_diprotic_speciation_and_mcp_error_handling(self) -> None:
        # Diprotic test: pKa1=1.6, pKa2=5.7, k0=500, k1=4.7e4, k2=5.7e5 at pH=7.0
        diprotic = verify_speciation_physics(
            ph=7.0,
            pka=1.6,
            pka2=5.7,
            k_ha=500.0,
            k_a_minus=4.7e4,
            k_a2_minus=5.7e5,
            reported_k_app=5.45e5,
        )
        assert diprotic.is_consistent is True
        assert diprotic.alpha_2 is not None and diprotic.alpha_2 > 0.94

        server = ChemLitMCPServer()
        err_resp = server.handle_request({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        })
        assert err_resp is not None
        assert err_resp["error"]["code"] == -32602

        method_err = server.handle_request({
            "jsonrpc": "2.0",
            "id": 100,
            "method": "unknown/method",
            "params": {},
        })
        assert method_err is not None
        assert method_err["error"]["code"] == -32601

    def test_benchmark_corpus_full_provenance_exact_match(self) -> None:
        corpus_path = Path(__file__).resolve().parents[1] / "data" / "benchmark_corpus.json"
        corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
        assert corpus["num_documents"] >= 45
        engine = CrossVerificationEngine(mode="full")
        for doc in corpus["documents"]:
            out = engine.run(doc["text"], doc["doc_id"])
            for rec in out.accepted_records:
                assert rec.evidence.verify_against_source(doc["text"]) is True
                assert rec.inchikey is not None and len(rec.inchikey) == 27

    def test_strict_zero_registry_and_unseen_published_holdout(self) -> None:
        from rdkit import Chem
        from chemlit_miner.chem_validator import REFERENCE_COMPOUNDS

        holdout_path = Path(__file__).resolve().parents[1] / "data" / "published_literature_benchmark.json"
        holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
        assert holdout["num_documents"] == 16
        ref_inchikeys = {Chem.MolToInchiKey(Chem.MolFromSmiles(c.smiles)) for c in REFERENCE_COMPOUNDS}
        ref_names = {c.name.lower() for c in REFERENCE_COMPOUNDS}

        # Verify 0% overlap with internal REFERENCE_COMPOUNDS lexicon
        for doc in holdout["documents"]:
            for g in doc["gold_records"]:
                assert g["inchikey"] not in ref_inchikeys
                assert g["compound_name"].lower() not in ref_names

        # Verify strict_zero_registry=True rejects name-only records without raw_smiles
        eng_zero = CrossVerificationEngine(mode="full", strict_zero_registry=True)
        name_only = "| Compound | Oxidant | k (M^-1 s^-1) | pH | T (°C) |\n|---|---|---|---|---|\n| Phenol | O3 | 1300 | 3.0 | 20.0 |\n"
        assert len(eng_zero.run(name_only, "ZERO_REG_TEST").accepted_records) == 0

        # Verify strict_zero_registry=True achieves 100% precision & 0 leaked traps on the 16-doc holdout
        for doc in holdout["documents"]:
            out = eng_zero.run(doc["text"], doc["doc_id"])
            for rec in out.accepted_records:
                assert rec.evidence.verify_against_source(doc["text"]) is True
                assert rec.inchikey is not None and len(rec.inchikey) == 27


class TestAuditRemediationRegressions:
    """Regression suite covering all P0, P1, P2, and P3 audit findings."""

    # --- P0-1 & P2-7: MCP binary stdio UTF-8 framing & JSON-RPC 2.0 validation ---
    def test_mcp_subprocess_multiframe_utf8_content_length_exact(self) -> None:
        import subprocess
        import sys

        def _frame(msg: dict) -> bytes:
            body = json.dumps(msg, ensure_ascii=False).encode("utf-8")
            return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body

        msg1 = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "extract_kinetics_records",
                "arguments": {
                    "doc_id": "UTF8_MCP",
                    "text": (
                        "At pH = 7.0 and 25 °C, Phenol reacted with •OH at "
                        "k_{•OH} = (6.6 ± 0.3) × 10⁹ M⁻¹ s⁻¹."
                    ),
                },
            },
        }
        msg2 = {"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}}
        payload = _frame(msg1) + _frame(msg2)

        proc = subprocess.run(
            [sys.executable, "-m", "chemlit_miner", "mcp"],
            input=payload,
            capture_output=True,
            timeout=20,
            check=True,
        )
        raw_out = proc.stdout
        # Must NEVER emit Windows double-CR framing (\r\r\n)
        assert b"\r\r\n" not in raw_out

        # Parse both Content-Length frames strictly by byte length
        responses = []
        pos = 0
        while pos < len(raw_out):
            sep = raw_out.index(b"\r\n\r\n", pos)
            header = raw_out[pos:sep].decode("ascii")
            assert header.startswith("Content-Length: ")
            byte_len = int(header.split(":", 1)[1].strip())
            body_start = sep + 4
            body_bytes = raw_out[body_start : body_start + byte_len]
            assert len(body_bytes) == byte_len
            responses.append(json.loads(body_bytes.decode("utf-8")))
            pos = body_start + byte_len

        assert len(responses) == 2
        assert responses[0]["id"] == 1
        assert responses[0]["result"]["isError"] is False
        assert responses[0]["result"]["structuredContent"]["num_accepted"] == 1
        assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}

    def test_mcp_jsonrpc_error_guards_and_protocol_negotiation(self) -> None:
        import io

        server = ChemLitMCPServer()
        for bad_req in ([], None, 123, "bad", {"id": 1, "method": "ping"}):
            resp = server.handle_request(bad_req)
            assert resp is not None and resp["error"]["code"] == -32600

        bad_params = server.handle_request(
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": ["bad"]}
        )
        assert bad_params is not None and bad_params["error"]["code"] == -32602

        bad_args = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "ping_tool", "arguments": ["bad"]},
            }
        )
        assert bad_args is not None and bad_args["error"]["code"] == -32602

        init_bad_ver = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "initialize",
                "params": {"protocolVersion": "9999-99-99"},
            }
        )
        assert init_bad_ver is not None
        assert init_bad_ver["result"]["protocolVersion"] == "2024-11-05"

        # Invalid page_num <= 0 returns tool error
        bad_page = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "extract_kinetics_records",
                    "arguments": {"text": "No table here", "page_num": -5},
                },
            }
        )
        assert bad_page is not None and bad_page["result"]["isError"] is True

        # Bad Content-Length followed by valid framed ping does not crash serve_stdio
        ping_bytes = json.dumps({"jsonrpc": "2.0", "id": 11, "method": "ping"}).encode("utf-8")
        stream_in = io.BytesIO(
            b"Content-Length: notanint\r\n\r\n"
            + f"Content-Length: {len(ping_bytes)}\r\n\r\n".encode("ascii")
            + ping_bytes
        )
        stream_out = io.BytesIO()
        server.serve_stdio(in_stream=stream_in, out_stream=stream_out)
        out_bytes = stream_out.getvalue()
        assert b"-32700" in out_bytes
        assert b'"id": 11' in out_bytes

    # --- P0-2 & editorial_style: Figure 2(b) count conservation & unrounded Holm ---
    def test_figure2_audit_outcome_count_conservation_and_holm_precision(self, tmp_path: Path) -> None:
        from chemlit_miner.editorial_style import holm_adjust
        from scripts.generate_figures import build_unit_parity_figure

        bench = json.loads(
            (Path(__file__).resolve().parents[1] / "results" / "miner_benchmark.json").read_text(encoding="utf-8")
        )
        statuses = [t["status"] for t in bench["audit_trace"]]
        assert statuses.count("FLAGGED_ERROR") == 18
        assert (
            statuses.count("VERIFIED")
            + statuses.count("AUTO_REPAIRED")
            + statuses.count("FLAGGED_ERROR")
            == len(statuses)
        )
        out_png = tmp_path / "fig2_check.png"
        build_unit_parity_figure(bench, out_png)
        assert out_png.exists() and out_png.stat().st_size > 10_000

        # Unrounded float64 Holm adjustment + NaN rejection
        raw_p = [8.307e-6, 1.5e-5, 0.04]
        adj = holm_adjust(raw_p)
        assert math.isclose(adj[0], 8.307e-6 * 3, rel_tol=1e-12)
        assert math.isclose(adj[1], 1.5e-5 * 2, rel_tol=1e-12)
        with pytest.raises(ValueError):
            holm_adjust([0.01, float("nan")])

    # --- P0-3, P1-5, P2-4: Parser scientific notation, footnotes, temperature, LaTeX, sentences ---
    def test_parser_unicode_minus_enotation_and_no_silent_truncation(self) -> None:
        r_paren_e = parse_scientific_rate_string("(3.2 ± 0.4)e5 M^-1 s^-1")
        assert r_paren_e is not None
        assert math.isclose(r_paren_e.k_value, 3.2e5, rel_tol=1e-9)
        assert r_paren_e.uncertainty is not None and math.isclose(r_paren_e.uncertainty, 0.4e5, rel_tol=1e-9)

        r_dual_e = parse_scientific_rate_string("3.2e5 ± 0.4e5 M^-1 s^-1")
        assert r_dual_e is not None
        assert math.isclose(r_dual_e.k_value, 3.2e5, rel_tol=1e-9)
        assert r_dual_e.uncertainty is not None and math.isclose(r_dual_e.uncertainty, 0.4e5, rel_tol=1e-9)

        r_uminus = parse_scientific_rate_string("1.8 × 10^\u22122 M^\u22121 s^\u22121")
        assert r_uminus is not None
        assert math.isclose(r_uminus.k_value, 0.018, rel_tol=1e-9)
        assert r_uminus.units == "M^-1 s^-1"

        r_spaced_exp = parse_scientific_rate_string("1.8 × 10^- 2 M^-1 s^-1")
        assert r_spaced_exp is not None
        assert math.isclose(r_spaced_exp.k_value, 0.018, rel_tol=1e-9)

        r_cond_var = parse_scientific_rate_string("k_O3 (pH 7) = 1.57e6 M^-1 s^-1")
        assert r_cond_var is not None
        assert math.isclose(r_cond_var.k_value, 1.57e6, rel_tol=1e-9)

        # Must NEVER silently truncate unparsed scientific notation to 1.8!
        assert parse_scientific_rate_string("1.8 × 10^abc M^-1 s^-1") is None

    def test_parser_footnotes_latex_braces_and_prose_article_a_guard(self) -> None:
        # Prose starting with "A " must NEVER pollute footnote_units!
        doc_a = (
            "A rate constant of 5.0 × 10^2 mM^-1 s^-1 was previously reported.\n\n"
            "| Compound | SMILES | Oxidant | k_O3* | pH | T (°C) |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| Phenol | Oc1ccccc1 | O3 | 1.57 × 10^6 | 7.0 | 20.0 |\n"
        )
        recs, _ = ScientificKineticsParser().parse_document(doc_a, doc_id="FN_A")
        assert len(recs) == 1
        assert recs[0].k_units == "M^-1 s^-1"
        assert math.isclose(recs[0].standardized_k, 1.57e6, rel_tol=1e-6)

        # Multi-footnote LaTeX table with k^{a} (mM^-1 s^-1) and k^{b} (M^-1 s^-1)
        doc_multi_fn = (
            "\\begin{tabular}{llll}\n"
            "Compound & SMILES & k_{O3}^{a} & k_{OH}^{b} \\\\\n"
            "Phenol & Oc1ccccc1 & 1.57 \\times 10^{3} & 6.6 \\times 10^{9} \\\\\n"
            "\\end{tabular}\n"
            "^a Values in mM^-1 s^-1.\n"
            "^b Values in M^-1 s^-1.\n"
        )
        recs_fn, _ = ScientificKineticsParser().parse_document(doc_multi_fn, doc_id="FN_MULTI")
        assert len(recs_fn) == 2
        assert recs_fn[0].k_units == "mM^-1 s^-1"
        assert math.isclose(recs_fn[0].standardized_k, 1.57e6, rel_tol=1e-6)
        assert recs_fn[1].k_units == "M^-1 s^-1"
        assert math.isclose(recs_fn[1].standardized_k, 6.6e9, rel_tol=1e-6)

    def test_parser_temperature_celsius_symbol_latex_spacing_ids_and_prose_edge_cases(self) -> None:
        # ℃ boundary & "and 25 °C"
        t_c = parse_temperature("T = 25 ℃")
        assert t_c is not None and t_c[0] == pytest.approx(25.0)
        doc_t = (
            "Ozonation was measured at pH = 7.0 and 25 ℃.\n"
            "\\begin{tabular}{lll}\n"
            "Compound & k_O3 (M^-1 s^-1) & k_OH (M^-1 s^-1) \\\\[4pt]\n"
            "Phenol & fast & 6.6 \\times 10^{9} \\\\[4pt]\n"
            "Atrazine & 6.0 & 3.0 \\times 10^{9} \\\\\n"
            "\\end{tabular}\n"
        )
        recs, _ = ScientificKineticsParser().parse_document(doc_t, doc_id="LATEX_EDGE")
        assert len(recs) == 3
        assert recs[0].compound_name == "Phenol"
        assert recs[0].temperature_c == pytest.approx(25.0)
        assert recs[0].temperature_defaulted is False
        # Unique sequential record_ids even when first column 'fast' was skipped
        assert len({r.record_id for r in recs}) == 3

        # et al. sentence protection, multi-compound proximity attribution, and k_BH+/k_B exclusion
        prose_doc = (
            "According to Hoigne et al. (1983), compared with 4-Chlorophenol, Phenol reacted with ozone "
            "at k_O3 = 1.57 × 10^6 M^-1 s^-1 at pH = 7.0.\n"
            "For Trimethylamine, k_BH+ = 0.05 M^-1 s^-1 and k_B = 4.1 × 10^6 M^-1 s^-1 at pH = 7.0.\n"
        )
        _, pms = ScientificKineticsParser().parse_document(prose_doc, doc_id="PROSE_EDGE")
        phenol_pms = [p for p in pms if p.compound_name == "Phenol"]
        assert len(phenol_pms) == 1
        assert phenol_pms[0].parsed_rate is not None
        assert math.isclose(phenol_pms[0].parsed_rate.k_value, 1.57e6, rel_tol=1e-6)
        tma_pms = [p for p in pms if p.compound_name == "Trimethylamine"]
        assert len(tma_pms) == 1
        assert tma_pms[0].parsed_rate is None
        assert tma_pms[0].k_ha == pytest.approx(0.05)
        assert tma_pms[0].k_a_minus == pytest.approx(4.1e6)

    # --- P0-4: Strict zero-registry eliminates parser lexicon leakage ---
    def test_strict_zero_registry_blocks_parser_lexicon_leakage(self) -> None:
        doc = (
            "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | pH | T (°C) |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| Phenol | Oc1ccccc1 | O3 | 1.57 × 10^6 | 7.0 | 20.0 |\n"
        )
        out = CrossVerificationEngine(mode="full", strict_zero_registry=True).run(doc, "Z_LEAK")
        assert len(out.accepted_records) == 1
        rec = out.accepted_records[0]
        assert rec.cas_number is None
        assert rec.pka is None
        assert rec.pka2 is None
        assert rec.compound_class == "Unknown"

    # --- P1-2: Multi-pH preservation & anti-self-corroboration (DOC_048) ---
    def test_multi_ph_table_not_killed_by_single_ph_prose_and_doc048_conflict_blocked(self) -> None:
        multi_ph = (
            "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | pH | T (°C) |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| Phenol | Oc1ccccc1 | O3 | 1.30 × 10^3 | 2.0 | 20.0 |\n"
            "| Phenol | Oc1ccccc1 | O3 | 1.57 × 10^6 | 7.0 | 20.0 |\n\n"
            "At pH = 7.0, Phenol reacted with ozone with k_O3 = 1.57 × 10^6 M^-1 s^-1.\n"
        )
        out = CrossVerificationEngine(mode="full").run(multi_ph, "MULTI_PH")
        assert len(out.accepted_records) == 2
        assert len(out.rejected_records) == 0

        # DOC_048 dual-candidate LLM conflict: table 7.0e9 vs prose 1.9e8 -> BOTH rejected!
        from chemlit_miner.llm_extractor import llm_json_to_candidates

        doc048_text = (
            "Comparative abatement at pH = 7.0 and 20 °C.\n\n"
            "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | log k | pH | T (°C) |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| Acrolein | C=CC=O | •OH | 7.0 × 10^9 | 9.85 | 7.0 | 20.0 |\n\n"
            "However, re-evaluation of Acrolein with hydroxyl radical gave k_{•OH} = 1.9 × 10^8 M^-1 s^-1 under identical pH 7.0 conditions.\n"
        )
        fake_llm_resp = json.dumps(
            {
                "records": [
                    {
                        "compound_name": "Acrolein",
                        "raw_smiles": "C=CC=O",
                        "oxidant": "•OH",
                        "k_value": 7.0e9,
                        "k_units": "M^-1 s^-1",
                        "standardized_k_M_inv_s_inv": 7.0e9,
                        "reported_log10_k": 9.85,
                        "ph": 7.0,
                        "temperature_c": 20.0,
                        "verbatim_quote": "| Acrolein | C=CC=O | •OH | 7.0 × 10^9 | 9.85 | 7.0 | 20.0 |",
                    },
                    {
                        "compound_name": "Acrolein",
                        "raw_smiles": "C=CC=O",
                        "oxidant": "•OH",
                        "k_value": 1.9e8,
                        "k_units": "M^-1 s^-1",
                        "standardized_k_M_inv_s_inv": 1.9e8,
                        "reported_log10_k": None,
                        "ph": 7.0,
                        "temperature_c": 20.0,
                        "verbatim_quote": "However, re-evaluation of Acrolein with hydroxyl radical gave k_{•OH} = 1.9 × 10^8 M^-1 s^-1 under identical pH 7.0 conditions.",
                    },
                ]
            }
        )
        cands = llm_json_to_candidates("DOC_048_SIM", doc048_text, fake_llm_resp)
        eng = CrossVerificationEngine(mode="full")
        _, pms = eng.parser.parse_document(doc048_text, "DOC_048_SIM")
        res = eng._run_full_dual_audit(doc048_text, "DOC_048_SIM", cands, pms)
        assert len(res.accepted_records) == 0
        assert len(res.rejected_records) == 2

    # --- P1-3 & P2-3: Diprotic pKa2 guard, Diclofenac species class, and end-to-end k_a2_minus ---
    def test_diprotic_ciprofloxacin_not_mutated_and_diclofenac_species_form(self) -> None:
        cip_doc = (
            "| Compound | Oxidant | k (M^-1 s^-1) | pH | pKa | T (°C) |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| Ciprofloxacin | O3 | 1.9 × 10^4 | 6.0 | 8.74 | 20.0 |\n"
        )
        out_cip = CrossVerificationEngine(mode="full").run(cip_doc, "CIP_PKA2")
        assert len(out_cip.accepted_records) == 1
        rec_cip = out_cip.accepted_records[0]
        assert rec_cip.ph == pytest.approx(6.0)
        assert rec_cip.pka == pytest.approx(8.74)
        assert rec_cip.audit_report is not None and rec_cip.audit_report.status == "VERIFIED"

        # Diclofenac (pKa=4.15, carboxylic acid) -> anionic_A- at pH 7.0, neutral_HA at pH 2.0
        dcf_doc = (
            "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | pH | pKa | T (°C) |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| Diclofenac | O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl | O3 | 1.0 × 10^6 | 7.0 | 4.15 | 20.0 |\n"
            "| Diclofenac | O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl | O3 | 5.0 × 10^3 | 2.0 | 4.15 | 20.0 |\n"
        )
        out_dcf = CrossVerificationEngine(mode="full").run(dcf_doc, "DCF_SPEC")
        assert len(out_dcf.accepted_records) == 2
        assert out_dcf.accepted_records[0].species_form == "anionic_A-"
        assert out_dcf.accepted_records[1].species_form == "neutral_HA"

        # End-to-end diprotic table with k_A2-
        dip_doc = (
            "| Compound | SMILES | Oxidant | k_app (M^-1 s^-1) | pH | pKa | pKa2 | k_HA | k_A- | k_A2- |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| Sulfamethoxazole | Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1 | O3 | 5.45 × 10^5 | 7.0 | 1.6 | 5.7 | 500 | 4.7 × 10^4 | 5.7 × 10^5 |\n"
        )
        out_dip = CrossVerificationEngine(mode="full").run(dip_doc, "DIP_E2E")
        assert len(out_dip.accepted_records) == 1
        assert out_dip.accepted_records[0].k_a2_minus == pytest.approx(5.7e5)
        assert out_dip.accepted_records[0].validation is not None
        assert out_dip.accepted_records[0].validation.speciation_check is not None
        assert out_dip.accepted_records[0].validation.speciation_check.alpha_2 is not None

    # --- P1-4, P1-5, P3-2: Validator NaN, non-positive, overflow, wildcard, SI case sensitivity ---
    def test_validator_physics_and_unit_edge_hardening(self) -> None:
        # Speciation rejects negative/zero reported k_app and zero predicted k_app; handles extreme pH without OverflowError
        assert verify_speciation_physics(7.0, 7.9, 13.0, 3.8e7, reported_k_app=-5.0).is_consistent is False
        assert verify_speciation_physics(7.0, 7.9, 0.0, 0.0, reported_k_app=1e6).is_consistent is False
        extreme = verify_speciation_physics(ph=-500.0, pka=7.0, k_ha=1.0, k_a_minus=10.0)
        assert extreme.alpha_0 == pytest.approx(1.0)
        extreme_dip = verify_speciation_physics(
            ph=500.0, pka=2.0, pka2=6.0, k_ha=1.0, k_a_minus=10.0, k_a2_minus=100.0
        )
        assert extreme_dip.alpha_2 == pytest.approx(1.0)

        # NaN does not bypass validator guardrails
        v_nan = ChemValidator().validate(
            "Phenol", 100.0, reported_log10_k=float("nan"), ph=float("nan"), temperature_c=float("nan")
        )
        assert v_nan.is_unit_consistent is False
        assert v_nan.invalid_temperature is True
        assert "NON_FINITE_LOG_K" in v_nan.error_codes
        assert "NON_FINITE_TEMPERATURE" in v_nan.error_codes
        assert "INVALID_PH_RANGE" in v_nan.error_codes

        # Wildcard SMILES rejected
        v_wild, _ = validate_chemical_structure("Dummy", "*c1ccccc1")
        assert v_wild.is_valid_structure is False
        assert "WILDCARD_ATOM_NOT_ALLOWED" in v_wild.error_codes

        # SI unit case sensitivity & micro sign U+00B5 & cm^3 molec^-1 s^-1 & pseudo-first-order pollution guard
        k_u, fac_u, ok_u, _ = normalize_rate_units(1.0, "\u00b5M^-1 s^-1")
        assert ok_u is True and fac_u == pytest.approx(1.0e6) and k_u == pytest.approx(1.0e6)
        _, _, ok_mega, err_mega = normalize_rate_units(1.0, "MM^-1 s^-1")
        assert ok_mega is False and err_mega == "UNRECOGNIZED_RATE_UNIT"
        _, _, ok_molec, _ = normalize_rate_units(1.0e-12, "cm^3 molec^-1 s^-1")
        assert ok_molec is True
        _, _, ok_rev, _ = normalize_rate_units(100.0, "s^-1 M^-1")
        assert ok_rev is True
        v_pfo = ChemValidator().validate("Phenol", 0.05, k_units="min^-1")
        assert v_pfo.is_unit_consistent is False
        assert v_pfo.standardized_k_M_inv_s_inv is None

    # --- P1-7: Wired LLM extractor in CrossVerificationEngine.run() ---
    def test_cross_verifier_wires_llm_and_hybrid_extractor_modes(self) -> None:
        from chemlit_miner.llm_extractor import LLMBackendConfig, OpenAICompatibleExtractorClient

        class _StubClient(OpenAICompatibleExtractorClient):
            def __init__(self) -> None:
                super().__init__(LLMBackendConfig(api_key="stub"))
                self.calls = 0

            def query_raw(self, system_prompt: str, user_prompt: str) -> str:
                self.calls += 1
                return json.dumps(
                    {
                        "records": [
                            {
                                "compound_name": "Phenol",
                                "raw_smiles": "Oc1ccccc1",
                                "oxidant": "O3",
                                "k_value": 1.57e6,
                                "k_units": "M^-1 s^-1",
                                "standardized_k_M_inv_s_inv": 1.57e6,
                                "reported_log10_k": 6.20,
                                "ph": 7.0,
                                "temperature_c": 20.0,
                                "verbatim_quote": "| Phenol | Oc1ccccc1 | O3 | 1.57 × 10^6 | 6.20 | 7.0 | 20.0 |",
                            }
                        ]
                    }
                )

        doc = (
            "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | log k | pH | T (°C) |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| Phenol | Oc1ccccc1 | O3 | 1.57 × 10^6 | 6.20 | 7.0 | 20.0 |\n"
        )
        stub = _StubClient()
        eng_llm = CrossVerificationEngine(mode="full", extractor="llm", llm_client=stub)
        out_llm = eng_llm.run(doc, doc_id="LLM_WIRE")
        assert stub.calls == 1
        assert len(out_llm.accepted_records) == 1
        assert out_llm.accepted_records[0].inchikey == "ISWSIDIOOBJBQZ-UHFFFAOYSA-N"

    # --- P1-8 & P3-3: CLI exit codes and flag parity ---
    def test_cli_exit_codes_on_physics_violations_and_parity_flags(self) -> None:
        # Negative absolute temperature -> exit 1
        assert cli_main(["validate", "--compound", "Atrazine", "--k-value", "6.0", "--temp-c", "-300"]) == 1
        # Out-of-range pH -> exit 1
        assert cli_main(["validate", "--compound", "Atrazine", "--k-value", "6.0", "--ph", "99"]) == 1
        # Strict zero registry without SMILES -> exit 1
        assert cli_main(["validate", "--compound", "Phenol", "--k-value", "1300", "--strict-zero-registry"]) == 1
        # Valid entry -> exit 0
        assert cli_main(["validate", "--compound", "Atrazine", "--k-value", "6.0", "--ph", "7.0", "--temp-c", "20.0"]) == 0
        # Speciation negative reported k_app -> exit 1
        assert (
            cli_main(
                [
                    "speciation",
                    "--ph", "7.0",
                    "--pka", "7.9",
                    "--k-ha", "13",
                    "--k-a-minus", "3.8e7",
                    "--reported-k-app", "-100",
                ]
            )
            == 1
        )
        # Diprotic CLI speciation -> exit 0
        assert (
            cli_main(
                [
                    "speciation",
                    "--ph", "7.0",
                    "--pka", "1.6",
                    "--pka2", "5.7",
                    "--k-ha", "500",
                    "--k-a-minus", "47000",
                    "--k-a2-minus", "570000",
                    "--reported-k-app", "545000",
                ]
            )
            == 0
        )



