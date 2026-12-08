"""Dual-Agent Cross-Verification Engine (Extractor x Domain-Physics Auditor).

Implements the OmniHarness-inspired Generator-Auditor architecture for scientific
literature mining:
  - Agent 1 (ExtractorAgent): Parses Markdown/LaTeX tables, footnotes, and prose
    (supports deterministic scientific parser, opt-in LLM backend, or hybrid extraction).
  - Agent 2 (DomainPhysicsAuditor): Executes RDKit structure sanitization, unit & log10(k)
    parity checks, Smoluchowski diffusion bounds, Henderson-Hasselbalch speciation checks,
    and table-vs-prose conflict reconciliation with exact character-offset provenance.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from .chem_validator import (
    ChemValidator,
    _diprotic_fractions,
    infer_ionizable_profile,
    lookup_reference_compound,
    normalize_rate_units,
    validate_chemical_structure,
    verify_speciation_physics,
)
from .llm_extractor import (
    LLMBackendConfig,
    OpenAICompatibleExtractorClient,
    _source_mentions_kelvin_value,
)
from .parser import ProseMention, ScientificKineticsParser
from .schema import (
    ChemAuditReport,
    CrossCheckAuditLog,
    EvidenceSpan,
    ReactionKineticsRecord,
)

PipelineMode = Literal["baseline", "rdkit_gate", "full"]
ExtractorMode = Literal["deterministic", "llm", "hybrid"]


@dataclass
class ExtractionRunOutput:
    """Complete output of running an extraction + verification pipeline on an excerpt."""

    doc_id: str
    pipeline_mode: PipelineMode
    accepted_records: List[ReactionKineticsRecord]
    rejected_records: List[ReactionKineticsRecord]
    all_candidates: List[ReactionKineticsRecord]
    audit_reports: List[ChemAuditReport]


def _spans_overlap(a: Optional[EvidenceSpan], b: Optional[EvidenceSpan]) -> bool:
    """Return True if two verified character spans overlap in the same document."""
    if a is None or b is None:
        return False
    if a.doc_id != b.doc_id or a.char_end <= a.char_start or b.char_end <= b.char_start:
        return False
    return max(a.char_start, b.char_start) < min(a.char_end, b.char_end)


def _is_table_candidate(rec: ReactionKineticsRecord) -> bool:
    """Heuristic distinguishing table-sourced candidates from prose-sourced candidates."""
    loc = rec.evidence.locator.lower()
    if "table" in loc:
        return True
    if "prose" in loc or rec.metadata.get("extracted_from_prose"):
        return False
    q = rec.evidence.verbatim_quote
    return ("|" in q) or ("&" in q)


class CrossVerificationEngine:
    """Dual-Agent Extractor x Domain-Physics Auditor pipeline."""

    def __init__(
        self,
        mode: PipelineMode = "full",
        validator: Optional[ChemValidator] = None,
        llm_config: Optional[LLMBackendConfig] = None,
        strict_zero_registry: bool = False,
        extractor: ExtractorMode = "deterministic",
        llm_client: Optional[OpenAICompatibleExtractorClient] = None,
    ) -> None:
        self.mode: PipelineMode = mode
        self.strict_zero_registry: bool = strict_zero_registry
        self.extractor: ExtractorMode = extractor
        self.validator = validator or ChemValidator(strict_zero_registry=strict_zero_registry)
        self.llm_client: Optional[OpenAICompatibleExtractorClient] = (
            llm_client if llm_client is not None else (OpenAICompatibleExtractorClient(llm_config) if llm_config else None)
        )

        if extractor in ("llm", "hybrid") and self.llm_client is None:
            raise ValueError(
                f"llm_config or llm_client is required when extractor='{extractor}'."
            )

        if mode == "baseline":
            # Naive single-pass extractor: no OCR glyph repair, no footnote unit lookup, table-first only
            self.parser = ScientificKineticsParser(
                enable_ocr_repair=False,
                parse_footnotes=False,
                extract_prose_standalone=True,
                strict_zero_registry=strict_zero_registry,
            )
        elif mode == "rdkit_gate":
            # OCR-aware parser + RDKit structure sanitization gate, without prose/physics cross-audit
            self.parser = ScientificKineticsParser(
                enable_ocr_repair=True,
                parse_footnotes=False,
                extract_prose_standalone=True,
                strict_zero_registry=strict_zero_registry,
            )
        else:
            # Full parser with OCR repair, footnote unit resolution, and prose cross-verification
            self.parser = ScientificKineticsParser(
                enable_ocr_repair=True,
                parse_footnotes=True,
                extract_prose_standalone=True,
                strict_zero_registry=strict_zero_registry,
            )

    def _canonical_comp_key(self, name: str) -> str:
        if self.strict_zero_registry:
            return name.strip().lower()
        ref = lookup_reference_compound(name)
        return ref.name.lower() if ref else name.strip().lower()

    def _condition_key(
        self, rec: ReactionKineticsRecord
    ) -> Tuple[str, str, Optional[float], Optional[float]]:
        """Condition-aware 4-tuple key: (canonical_compound, oxidant, rounded_pH, rounded_T)."""
        ph_b = round(rec.ph, 1) if (rec.ph is not None and math.isfinite(rec.ph)) else None
        t_b = round(rec.temperature_c, 0) if math.isfinite(rec.temperature_c) else None
        return (self._canonical_comp_key(rec.compound_name), rec.oxidant, ph_b, t_b)

    @staticmethod
    def _conditions_compatible(
        ph1: Optional[float],
        ph2: Optional[float],
        t1: Optional[float],
        t2: Optional[float],
        *,
        t1_defaulted: bool = False,
        pka1: Optional[float] = None,
        pka2_prose: Optional[float] = None,
    ) -> bool:
        """Return True iff two observations describe compatible (pH, T) conditions (or a transposed pH/pKa pair)."""
        if ph1 is not None and ph2 is not None and math.isfinite(ph1) and math.isfinite(ph2):
            if abs(ph1 - ph2) > 0.25:
                # Allow match ONLY if (ph1, pka1) is the exact transposition of prose (ph2, pka2_prose)
                swap_compatible = (
                    pka1 is not None
                    and math.isfinite(pka1)
                    and abs(pka1 - ph2) <= 0.25
                    and (pka2_prose is None or abs(ph1 - pka2_prose) <= 0.25)
                )
                if not swap_compatible:
                    return False
        if (
            not t1_defaulted
            and t1 is not None
            and t2 is not None
            and math.isfinite(t1)
            and math.isfinite(t2)
            and abs(t1 - t2) > 2.0
        ):
            return False
        return True

    def merge_hybrid_candidates(
        self,
        text: str,
        doc_id: str,
        llm_cands: List[ReactionKineticsRecord],
        det_cands: List[ReactionKineticsRecord],
        prose_mentions: List[ProseMention],
    ) -> List[ReactionKineticsRecord]:
        """Merge LLM and deterministic candidates cleanly by (compound, oxidant, pH, T).

        Strictly forbids copying `reported_log10_k` or table metadata across non-overlapping
        prose vs. table spans.
        """
        det_by_key: Dict[Tuple[str, str, Optional[float], Optional[float]], ReactionKineticsRecord] = {}
        for dr in det_cands:
            det_by_key[self._condition_key(dr)] = dr

        merged: List[ReactionKineticsRecord] = []
        matched_det_keys = set()

        for lc in copy.deepcopy(llm_cands):
            ckey = self._condition_key(lc)
            # Locate matching deterministic table record by exact 4-tuple or compatible pH/swap
            dr = det_by_key.get(ckey)
            if dr is None:
                for dk, cand_dr in det_by_key.items():
                    if dk[0] == ckey[0] and dk[1] == ckey[1] and self._conditions_compatible(
                        cand_dr.ph,
                        lc.ph,
                        cand_dr.temperature_c,
                        lc.temperature_c,
                        t1_defaulted=cand_dr.temperature_defaulted,
                        pka1=cand_dr.pka,
                        pka2_prose=lc.pka,
                    ):
                        dr = cand_dr
                        ckey = dk
                        break

            if dr is not None:
                if not lc.evidence.verify_against_source(text):
                    if ckey not in matched_det_keys:
                        merged.append(dr)
                        matched_det_keys.add(ckey)
                    continue
                # Only copy deterministic table fields onto LLM candidates sourced from the SAME overlapping span!
                same_source_span = _spans_overlap(lc.evidence, dr.evidence)
                if same_source_span:
                    matched_det_keys.add(ckey)
                    if dr.k_units != "M^-1 s^-1" and lc.k_units == "M^-1 s^-1":
                        lc.k_units = dr.k_units
                    if lc.k_ha is None:
                        lc.k_ha = dr.k_ha
                    if lc.k_a_minus is None:
                        lc.k_a_minus = dr.k_a_minus
                    if lc.k_a2_minus is None:
                        lc.k_a2_minus = dr.k_a2_minus
                    if lc.reported_log10_k is None:
                        lc.reported_log10_k = dr.reported_log10_k
                    if lc.pka2 is None:
                        lc.pka2 = dr.pka2
                    # If the source table had NO inline SMILES, do not let an LLM-invented non-verbatim invalid SMILES override it
                    if dr.raw_smiles is None and lc.raw_smiles is not None and lc.raw_smiles not in text:
                        smi_check, _ = validate_chemical_structure(
                            lc.compound_name,
                            raw_smiles=lc.raw_smiles,
                            allow_lexicon_fallback_on_missing=False,
                            strict_zero_registry=self.strict_zero_registry,
                        )
                        if not smi_check.is_valid_structure:
                            lc.raw_smiles = None
                            lc.metadata.setdefault("ocr_repairs", []).append(
                                "Discarded non-verbatim LLM-guessed SMILES absent from source table"
                            )
                elif _is_table_candidate(lc):
                    matched_det_keys.add(ckey)
            merged.append(lc)

        # Promote deterministic table records missed completely by the LLM
        for dk, dr in det_by_key.items():
            if dk not in matched_det_keys:
                already_covered = any(
                    self._canonical_comp_key(m.compound_name) == dk[0]
                    and m.oxidant == dk[1]
                    and self._conditions_compatible(
                        dr.ph,
                        m.ph,
                        dr.temperature_c,
                        m.temperature_c,
                        t1_defaulted=dr.temperature_defaulted,
                        pka1=dr.pka,
                        pka2_prose=m.pka,
                    )
                    for m in merged
                )
                if not already_covered:
                    merged.append(dr)
                    matched_det_keys.add(dk)

        # Promote prose-only observations not covered by any table/LLM candidate under compatible conditions
        next_idx = len(merged) + 1
        for pm in prose_mentions:
            if pm.parsed_rate is None or pm.oxidant is None:
                continue
            p_comp = self._canonical_comp_key(pm.compound_name)
            already = any(
                self._canonical_comp_key(m.compound_name) == p_comp
                and m.oxidant == pm.oxidant
                and (
                    _spans_overlap(m.evidence, pm.evidence)
                    or self._conditions_compatible(
                        m.ph,
                        pm.ph,
                        m.temperature_c,
                        pm.temperature_c,
                        t1_defaulted=m.temperature_defaulted,
                        pka1=m.pka,
                        pka2_prose=pm.pka,
                    )
                )
                for m in merged
            )
            if not already:
                defaults = {
                    "temperature_c": merged[0].temperature_c if merged else 20.0,
                    "temperature_found": bool(merged and not merged[0].temperature_defaulted),
                    "water_matrix": merged[0].water_matrix if merged else "phosphate_buffer",
                }
                merged.append(
                    self.parser._prose_mention_to_record(
                        pm, doc_id=doc_id, rec_idx=next_idx, defaults=defaults
                    )
                )
                next_idx += 1

        return merged

    def run(
        self,
        text: str,
        doc_id: str = "DOC_UNKNOWN",
        page_num: int = 1,
        extractor: Optional[ExtractorMode] = None,
    ) -> ExtractionRunOutput:
        """Execute configured pipeline mode on a scientific document excerpt."""
        active_extractor: ExtractorMode = extractor or self.extractor
        if active_extractor in ("llm", "hybrid") and self.llm_client is None:
            raise ValueError(
                f"llm_config or llm_client is required when extractor='{active_extractor}'."
            )

        det_candidates, prose_mentions = self.parser.parse_document(
            text=text, doc_id=doc_id, page_num=page_num
        )

        if active_extractor == "llm":
            assert self.llm_client is not None
            candidates = self.llm_client.extract_candidates(
                text=text,
                doc_id=doc_id,
                page_num=page_num,
                strict_zero_registry=self.strict_zero_registry,
            )
        elif active_extractor == "hybrid":
            assert self.llm_client is not None
            llm_cands = self.llm_client.extract_candidates(
                text=text,
                doc_id=doc_id,
                page_num=page_num,
                strict_zero_registry=self.strict_zero_registry,
            )
            candidates = self.merge_hybrid_candidates(
                text=text,
                doc_id=doc_id,
                llm_cands=llm_cands,
                det_cands=det_candidates,
                prose_mentions=prose_mentions,
            )
        else:
            candidates = det_candidates
            # In full deterministic mode, promote prose-only observations not covered by compatible table rows!
            if self.mode == "full" and candidates and prose_mentions:
                next_idx = len(candidates) + 1
                for pm in prose_mentions:
                    if pm.parsed_rate is None or pm.oxidant is None:
                        continue
                    p_comp = self._canonical_comp_key(pm.compound_name)
                    covered = any(
                        self._canonical_comp_key(r.compound_name) == p_comp
                        and r.oxidant == pm.oxidant
                        and self._conditions_compatible(
                            r.ph,
                            pm.ph,
                            r.temperature_c,
                            pm.temperature_c,
                            t1_defaulted=r.temperature_defaulted,
                            pka1=r.pka,
                            pka2_prose=pm.pka,
                        )
                        for r in candidates
                    )
                    if not covered:
                        defaults = {
                            "temperature_c": candidates[0].temperature_c,
                            "temperature_found": not candidates[0].temperature_defaulted,
                            "water_matrix": candidates[0].water_matrix,
                        }
                        extra_rec = self.parser._prose_mention_to_record(
                            pm, doc_id=doc_id, rec_idx=next_idx, defaults=defaults
                        )
                        candidates.append(extra_rec)
                        next_idx += 1

        if self.mode == "baseline":
            return self._run_baseline(text, doc_id, candidates)
        if self.mode == "rdkit_gate":
            return self._run_rdkit_gate(text, doc_id, candidates)
        return self._run_full_dual_audit(text, doc_id, candidates, prose_mentions)

    def _run_baseline(
        self,
        text: str,
        doc_id: str,
        candidates: List[ReactionKineticsRecord],
    ) -> ExtractionRunOutput:
        accepted: List[ReactionKineticsRecord] = []
        reports: List[ChemAuditReport] = []
        for rec in candidates:
            # Baseline single-pass does not run RDKit sanitization or physics audit
            rec.canonical_smiles = rec.raw_smiles
            rep = ChemAuditReport(
                record_id=rec.record_id,
                status="VERIFIED",
                extractor_confidence=0.70,
                calibrated_confidence=0.70,
                prose_corroborated=False,
                structure_verified=False,
                unit_and_log_verified=False,
                physics_bounds_verified=False,
                speciation_verified=False,
                diagnostic_messages=["Baseline single-pass extraction (no cheminformatics/physics audit)."],
            )
            rec.audit_report = rep
            rec.audit_log = CrossCheckAuditLog(
                record_id=rec.record_id,
                extractor_confidence=0.70,
                auditor_verdict="VERIFIED",
                calibrated_confidence=0.70,
            )
            accepted.append(rec)
            reports.append(rep)

        return ExtractionRunOutput(
            doc_id=doc_id,
            pipeline_mode="baseline",
            accepted_records=accepted,
            rejected_records=[],
            all_candidates=candidates,
            audit_reports=reports,
        )

    def _run_rdkit_gate(
        self,
        text: str,
        doc_id: str,
        candidates: List[ReactionKineticsRecord],
    ) -> ExtractionRunOutput:
        accepted: List[ReactionKineticsRecord] = []
        rejected: List[ReactionKineticsRecord] = []
        reports: List[ChemAuditReport] = []

        for rec in candidates:
            chem_res, _ = validate_chemical_structure(
                rec.compound_name,
                raw_smiles=rec.raw_smiles,
                allow_lexicon_fallback_on_missing=not self.strict_zero_registry,
                strict_zero_registry=self.strict_zero_registry,
            )
            rec.validation = chem_res
            if not chem_res.is_valid_structure:
                rep = ChemAuditReport(
                    record_id=rec.record_id,
                    status="FLAGGED_ERROR",
                    extractor_confidence=0.75,
                    calibrated_confidence=0.05,
                    structure_verified=False,
                    error_flags=chem_res.error_codes,
                    diagnostic_messages=chem_res.validation_warnings,
                )
                rec.audit_report = rep
                rec.audit_log = CrossCheckAuditLog(
                    record_id=rec.record_id,
                    extractor_confidence=0.75,
                    auditor_verdict="REJECTED_HALLUCINATION",
                    rejection_reasons=chem_res.validation_warnings,
                    calibrated_confidence=0.05,
                )
                rejected.append(rec)
                reports.append(rep)
            else:
                rec.canonical_smiles = chem_res.canonical_smiles
                rec.inchikey = chem_res.inchikey
                rec.molecular_formula = chem_res.molecular_formula
                rec.exact_mw = chem_res.exact_mw
                rec.formal_charge = chem_res.formal_charge
                rep = ChemAuditReport(
                    record_id=rec.record_id,
                    status="VERIFIED",
                    extractor_confidence=0.78,
                    calibrated_confidence=0.82,
                    structure_verified=True,
                    diagnostic_messages=["Passed RDKit valence and canonicalization gate."],
                )
                rec.audit_report = rep
                rec.audit_log = CrossCheckAuditLog(
                    record_id=rec.record_id,
                    extractor_confidence=0.78,
                    auditor_verdict="VERIFIED",
                    calibrated_confidence=0.82,
                )
                accepted.append(rec)
                reports.append(rep)

        return ExtractionRunOutput(
            doc_id=doc_id,
            pipeline_mode="rdkit_gate",
            accepted_records=accepted,
            rejected_records=rejected,
            all_candidates=candidates,
            audit_reports=reports,
        )

    def _find_matching_prose(
        self, rec: ReactionKineticsRecord, prose_mentions: List[ProseMention]
    ) -> Optional[ProseMention]:
        """Match a candidate record against independent prose mentions under compatible (pH, T) conditions.

        Never returns a ProseMention whose character span overlaps `rec.evidence` (prevents self-corroboration).
        """
        target_key = self._canonical_comp_key(rec.compound_name)
        best: Optional[ProseMention] = None
        for pm in prose_mentions:
            if self._canonical_comp_key(pm.compound_name) != target_key:
                continue
            if pm.oxidant is not None and pm.oxidant != rec.oxidant:
                continue
            # Prevent prose-vs-self corroboration!
            if _spans_overlap(rec.evidence, pm.evidence):
                continue
            if not self._conditions_compatible(
                rec.ph,
                pm.ph,
                rec.temperature_c,
                pm.temperature_c,
                t1_defaulted=rec.temperature_defaulted,
                pka1=rec.pka,
                pka2_prose=pm.pka,
            ):
                continue
            best = pm
            if pm.parsed_rate is not None:
                return pm
        return best

    def _resolve_species_form(self, rec: ReactionKineticsRecord) -> str:
        """Infer dominant aqueous acid-base species using RDKit SMARTS functional groups and pKa(s)."""
        if rec.ph is None and rec.pka is not None:
            return "intrinsic_species"
        if rec.ph is None or rec.pka is None or not (math.isfinite(rec.ph) and math.isfinite(rec.pka)):
            return "apparent_k_app"

        smiles = rec.canonical_smiles or rec.raw_smiles
        profile = infer_ionizable_profile(smiles)
        has_acid = (
            profile["has_carboxylic_acid"] or profile["has_phenol"] or profile["has_sulfonamide"]
        )
        has_base = (
            profile["has_aliphatic_amine"]
            or profile["has_primary_aniline"]
            or profile["has_basic_heterocycle"]
        )

        # Diprotic / ampholytic compounds (e.g., Ciprofloxacin zwitterion, Bisphenol A, Salicylic acid)
        if rec.pka2 is not None and math.isfinite(rec.pka2):
            p1, p2 = (rec.pka, rec.pka2) if rec.pka <= rec.pka2 else (rec.pka2, rec.pka)
            a0, a1, a2 = _diprotic_fractions(rec.ph, p1, p2)
            if has_acid and has_base:
                if a0 >= 0.85:
                    return "cationic_BH+"
                if a1 >= 0.70:
                    return "zwitterion"
                if a2 >= 0.85:
                    return "anionic_A-"
                return "apparent_k_app"
            # Pure diprotic acid (H2A -> HA- -> A2-)
            if a0 >= 0.85:
                return "neutral_HA"
            if a1 >= 0.85:
                return "anionic_A-"
            if a2 >= 0.85:
                return "dianionic_A2-"
            return "apparent_k_app"

        # Monoprotic classification driven by SMARTS chemistry first (fixes Diclofenac -COOH vs diarylamine!)
        is_acidic_dissociation: bool
        if profile["has_carboxylic_acid"] and rec.pka <= 6.5:
            is_acidic_dissociation = True
        elif (profile["has_phenol"] or profile["has_sulfonamide"]) and not profile["has_aliphatic_amine"]:
            is_acidic_dissociation = True
        elif has_base and not has_acid:
            is_acidic_dissociation = False
        elif not any(profile.values()):
            # Fallback only when no SMILES available
            is_acidic_dissociation = rec.compound_class not in ("Amines", "Beta-blockers", "Triazines")
        else:
            # Mixed functional groups with a single reported pKa: carboxylic/phenolic <= 10.5 unless aliphatic amine dominates
            is_acidic_dissociation = not (profile["has_aliphatic_amine"] and rec.pka >= 8.0)

        if not is_acidic_dissociation:
            if rec.ph <= rec.pka - 2.0:
                return "cationic_BH+"
            if rec.ph >= rec.pka + 2.0:
                return "neutral_B"
        else:
            if rec.ph <= rec.pka - 2.0:
                return "neutral_HA"
            if rec.ph >= rec.pka + 2.0:
                return "anionic_A-"
        return "apparent_k_app"

    def _run_full_dual_audit(
        self,
        text: str,
        doc_id: str,
        candidates: List[ReactionKineticsRecord],
        prose_mentions: List[ProseMention],
    ) -> ExtractionRunOutput:
        accepted: List[ReactionKineticsRecord] = []
        rejected: List[ReactionKineticsRecord] = []
        reports: List[ChemAuditReport] = []

        for rec in candidates:
            repairs: List[str] = list(rec.metadata.get("ocr_repairs", []))
            error_flags: List[str] = []
            diagnostics: List[str] = []

            # Verify exact provenance offset on primary evidence
            prov_ok = rec.evidence.verify_against_source(text)
            if not prov_ok:
                error_flags.append("PROVENANCE_SPAN_MISMATCH")
                diagnostics.append("Primary evidence span failed exact character-offset verification.")

            # Step 1: Match against independent prose mentions under compatible (pH, T) conditions
            pm = self._find_matching_prose(rec, prose_mentions)
            prose_corroborated = False
            prose_std_k: Optional[float] = None

            if pm is not None and pm.evidence.verify_against_source(text):
                rec.prose_evidence = pm.evidence
                if rec.k_ha is None and pm.k_ha is not None:
                    rec.k_ha = pm.k_ha
                if rec.k_a_minus is None and pm.k_a_minus is not None:
                    rec.k_a_minus = pm.k_a_minus
                if rec.k_a2_minus is None and pm.k_a2_minus is not None:
                    rec.k_a2_minus = pm.k_a2_minus
                if rec.reported_log10_k is None and pm.reported_log10_k is not None:
                    rec.reported_log10_k = pm.reported_log10_k
                if rec.temperature_defaulted and pm.temperature_c is not None:
                    rec.temperature_c = pm.temperature_c
                    rec.temperature_k = round(pm.temperature_c + 273.15, 4)
                    rec.temperature_defaulted = False
                if rec.radical_scavenger is None and pm.radical_scavenger is not None:
                    rec.radical_scavenger = pm.radical_scavenger

                if pm.parsed_rate is not None:
                    p_units = pm.parsed_rate.units or "M^-1 s^-1"
                    prose_std_k, _, p_u_ok, _ = normalize_rate_units(pm.parsed_rate.k_value, p_units)
                    if not p_u_ok or not math.isfinite(prose_std_k) or prose_std_k <= 0.0:
                        prose_std_k = None

            # Track unit normalization repairs (e.g., mM^-1 s^-1 or M^-1 min^-1 -> M^-1 s^-1)
            norm_k_init, factor_init, u_ok_init, _ = normalize_rate_units(rec.k_value, rec.k_units)
            if u_ok_init and abs(factor_init - 1.0) > 1e-9:
                repairs.append(
                    f"Normalized rate units '{rec.k_units}' (factor={factor_init:.4g}) -> M^-1 s^-1"
                )

            # Step 2: Run initial ChemValidator pass
            val = self.validator.validate(
                compound_name=rec.compound_name,
                k_value=rec.k_value,
                k_units=rec.k_units,
                raw_smiles=rec.raw_smiles,
                reported_log10_k=rec.reported_log10_k,
                ph=rec.ph,
                pka=rec.pka,
                temperature_c=rec.temperature_c,
                k_ha=rec.k_ha,
                k_a_minus=rec.k_a_minus,
                pka2=rec.pka2,
                k_a2_minus=rec.k_a2_minus,
                inequality=rec.inequality,
            )

            # Step 3: Attempt deterministic, evidence-backed auto-repairs on recoverable anomalies
            if val.is_valid_structure:
                rec.canonical_smiles = val.canonical_smiles
                rec.inchikey = val.inchikey
                rec.molecular_formula = val.molecular_formula
                rec.exact_mw = val.exact_mw
                rec.formal_charge = val.formal_charge

                needs_revalidate = False
                rate_repaired = False

                # Repair 0: Source-corroborated Kelvin temperature entered in Celsius slot (e.g. 293.15 K -> 20.0 °C)
                if (
                    val.invalid_temperature
                    and math.isfinite(rec.temperature_c)
                    and 268.0 <= rec.temperature_c <= 378.0
                    and _source_mentions_kelvin_value(text, rec.temperature_c)
                ):
                    raw_k_temp = rec.temperature_c
                    rec.temperature_c = round(raw_k_temp - 273.15, 4)
                    rec.temperature_k = round(raw_k_temp, 4)
                    rec.temperature_defaulted = False
                    repairs.append(
                        f"Converted Kelvin temperature ({raw_k_temp:g} K -> {rec.temperature_c:g} °C) "
                        f"corroborated by source unit 'K'"
                    )
                    needs_revalidate = True

                # Repair 1 (Rate / Unit / OCR exponent): repair k BEFORE checking speciation-based pH/pKa swap
                if (
                    not val.is_unit_consistent
                    and val.standardized_k_M_inv_s_inv is not None
                    and val.standardized_k_M_inv_s_inv > 0.0
                ):
                    curr_k = val.standardized_k_M_inv_s_inv
                    if prose_std_k is not None and prose_std_k > 0.0:
                        log_diff_prose = abs(math.log10(curr_k) - math.log10(prose_std_k))
                        prose_matches_rep_log = (
                            rec.reported_log10_k is None
                            or abs(math.log10(prose_std_k) - rec.reported_log10_k)
                            <= self.validator.log_k_tolerance
                        )
                        if log_diff_prose > self.validator.log_k_tolerance and prose_matches_rep_log:
                            decade_shift = round(math.log10(prose_std_k) - math.log10(curr_k))
                            if abs(log_diff_prose - abs(decade_shift)) <= 0.08 and abs(decade_shift) in (1, 2, 3, 4):
                                old_std = rec.standardized_k
                                if (
                                    abs(decade_shift - 3) == 0
                                    and pm
                                    and pm.parsed_rate
                                    and pm.parsed_rate.units
                                    and "mm" in pm.parsed_rate.units.lower()
                                ):
                                    rec.k_units = pm.parsed_rate.units
                                    repairs.append(
                                        f"Repaired omitted mM^-1 s^-1 unit via prose cross-check: "
                                        f"{old_std:.3e} -> {prose_std_k:.3e} M^-1 s^-1"
                                    )
                                    error_flags.append("UNIT_MILLIMOLAR_TRAP_OR_1000X_SHIFT")
                                else:
                                    rec.k_value = prose_std_k
                                    rec.k_units = "M^-1 s^-1"
                                    repairs.append(
                                        f"Repaired {10**abs(decade_shift)}x OCR exponent misread in table "
                                        f"({old_std:.3e} -> {prose_std_k:.3e} M^-1 s^-1) corroborated by prose"
                                    )
                                    error_flags.append("OCR_EXPONENT_MISMATCH")
                                rec.standardized_k = prose_std_k
                                needs_revalidate = True
                                rate_repaired = True

                # Check table-vs-prose consistency when reported_log10_k did not already trigger Repair 1
                if (
                    prose_std_k is not None
                    and prose_std_k > 0.0
                    and val.standardized_k_M_inv_s_inv is not None
                    and val.standardized_k_M_inv_s_inv > 0.0
                    and not rate_repaired
                ):
                    curr_k = val.standardized_k_M_inv_s_inv
                    diff_vs_prose = abs(math.log10(curr_k) - math.log10(prose_std_k))
                    if diff_vs_prose <= self.validator.log_k_tolerance:
                        prose_corroborated = True
                    else:
                        # Check if speciation physics uniquely sides with prose over OCR-corrupted table
                        repaired_by_spec = False
                        if (
                            rec.ph is not None
                            and rec.pka is not None
                            and rec.k_ha is not None
                            and rec.k_a_minus is not None
                            and all(
                                math.isfinite(v)
                                for v in (rec.ph, rec.pka, rec.k_ha, rec.k_a_minus)
                            )
                            and rec.k_ha >= 0.0
                            and rec.k_a_minus >= 0.0
                        ):
                            spec_probe = verify_speciation_physics(
                                ph=rec.ph,
                                pka=rec.pka,
                                k_ha=rec.k_ha,
                                k_a_minus=rec.k_a_minus,
                                reported_k_app=prose_std_k,
                                pka2=rec.pka2,
                                k_a2_minus=rec.k_a2_minus,
                                tolerance_log=0.12,
                            )
                            if spec_probe.is_consistent:
                                old_std = rec.standardized_k
                                rec.k_value = prose_std_k
                                rec.k_units = "M^-1 s^-1"
                                rec.standardized_k = prose_std_k
                                repairs.append(
                                    f"Repaired table rate ({old_std:.3e} -> {prose_std_k:.3e} M^-1 s^-1) "
                                    f"via joint prose + Henderson-Hasselbalch speciation verification"
                                )
                                error_flags.append("OCR_EXPONENT_MISMATCH")
                                needs_revalidate = True
                                repaired_by_spec = True

                        if not repaired_by_spec:
                            if curr_k > self.validator.diffusion_limit and prose_std_k <= self.validator.diffusion_limit:
                                # Table had OCR diffusion-violating exponent, prose has true sub-diffusion value
                                old_std = rec.standardized_k
                                rec.k_value = prose_std_k
                                rec.k_units = "M^-1 s^-1"
                                rec.standardized_k = prose_std_k
                                repairs.append(
                                    f"Repaired diffusion-violating OCR table exponent ({old_std:.3e} -> "
                                    f"{prose_std_k:.3e} M^-1 s^-1) using prose value"
                                )
                                error_flags.append("OCR_EXPONENT_MISMATCH")
                                needs_revalidate = True
                            else:
                                error_flags.append("UNRESOLVED_TABLE_PROSE_CONFLICT")
                                diagnostics.append(
                                    f"Unresolved conflict between table ({curr_k:.3e}) and prose ({prose_std_k:.3e} M^-1 s^-1)."
                                )

                # Intermediate revalidation if rate changed, so speciation check evaluates on true k_app!
                if needs_revalidate:
                    val = self.validator.validate(
                        compound_name=rec.compound_name,
                        k_value=rec.k_value,
                        k_units=rec.k_units,
                        raw_smiles=rec.raw_smiles,
                        reported_log10_k=rec.reported_log10_k,
                        ph=rec.ph,
                        pka=rec.pka,
                        temperature_c=rec.temperature_c,
                        k_ha=rec.k_ha,
                        k_a_minus=rec.k_a_minus,
                        pka2=rec.pka2,
                        k_a2_minus=rec.k_a2_minus,
                        inequality=rec.inequality,
                    )
                    needs_revalidate = False
                    if (
                        prose_std_k is not None
                        and val.standardized_k_M_inv_s_inv is not None
                        and val.standardized_k_M_inv_s_inv > 0.0
                        and abs(math.log10(val.standardized_k_M_inv_s_inv) - math.log10(prose_std_k))
                        <= self.validator.log_k_tolerance
                    ):
                        prose_corroborated = True

                # Repair 2: pH <-> pKa column swap ONLY with multi-source corroboration!
                # Requires BOTH speciation swap confirmation AND prose (pKa/pH) or reference pKa corroboration,
                # OR explicit prose (both pH AND pKa) + reference pKa corroboration. Never auto-swaps on single weak signal!
                if val.ph_pka_swap_suspected and rec.ph is not None and rec.pka is not None:
                    ref = None if self.strict_zero_registry else lookup_reference_compound(rec.compound_name)
                    prose_ph_ok = pm is not None and pm.ph is not None and abs(pm.ph - rec.pka) <= 0.20
                    prose_pka_ok = pm is not None and pm.pka is not None and abs(pm.pka - rec.ph) <= 0.20
                    prose_contradicts_ph = pm is not None and pm.ph is not None and not prose_ph_ok
                    prose_contradicts_pka = pm is not None and pm.pka is not None and not prose_pka_ok
                    prose_confirms_swap = (
                        (prose_ph_ok or prose_pka_ok)
                        and not prose_contradicts_ph
                        and not prose_contradicts_pka
                    )
                    spec_confirms_swap = (
                        val.speciation_check is not None
                        and val.speciation_check.swapped_ph_pka_detected
                    )
                    ref_pkas = [pk for pk in (ref.pka, ref.pka2) if pk is not None] if ref else []
                    ref_confirms_swap = (
                        bool(ref_pkas)
                        and min(abs(rec.pka - pk) for pk in ref_pkas) > 0.65
                        and min(abs(rec.ph - pk) for pk in ref_pkas) <= 0.20
                        and 1.0 <= rec.pka <= 13.0
                    )
                    should_unswap = (
                        (spec_confirms_swap and (prose_confirms_swap or ref_confirms_swap))
                        or (prose_ph_ok and prose_pka_ok and ref_confirms_swap)
                    )
                    if should_unswap:
                        old_ph, old_pka = rec.ph, rec.pka
                        rec.ph, rec.pka = old_pka, old_ph
                        repairs.append(
                            f"Unswapped transposed pH/pKa columns: (pH={old_ph}, pKa={old_pka}) -> "
                            f"(pH={rec.ph}, pKa={rec.pka})"
                        )
                        error_flags.append("PH_PKA_COLUMN_SWAP")
                        needs_revalidate = True

                if needs_revalidate:
                    val = self.validator.validate(
                        compound_name=rec.compound_name,
                        k_value=rec.k_value,
                        k_units=rec.k_units,
                        raw_smiles=rec.raw_smiles,
                        reported_log10_k=rec.reported_log10_k,
                        ph=rec.ph,
                        pka=rec.pka,
                        temperature_c=rec.temperature_c,
                        k_ha=rec.k_ha,
                        k_a_minus=rec.k_a_minus,
                        pka2=rec.pka2,
                        k_a2_minus=rec.k_a2_minus,
                        inequality=rec.inequality,
                    )
                    if (
                        prose_std_k is not None
                        and val.standardized_k_M_inv_s_inv is not None
                        and val.standardized_k_M_inv_s_inv > 0.0
                        and abs(math.log10(val.standardized_k_M_inv_s_inv) - math.log10(prose_std_k))
                        <= self.validator.log_k_tolerance
                    ):
                        prose_corroborated = True

            if val.standardized_k_M_inv_s_inv is not None:
                rec.standardized_k = val.standardized_k_M_inv_s_inv

            rec.validation = val
            rec.species_form = self._resolve_species_form(rec)

            # Determine per-record verdict: VERIFIED vs AUTO_REPAIRED vs FLAGGED_ERROR
            unresolved_errors = list(val.error_codes)
            if "UNRESOLVED_TABLE_PROSE_CONFLICT" in error_flags:
                unresolved_errors.append("UNRESOLVED_TABLE_PROSE_CONFLICT")
            if "PROVENANCE_SPAN_MISMATCH" in error_flags:
                unresolved_errors.append("PROVENANCE_SPAN_MISMATCH")

            is_rejected = (
                not val.is_valid_structure
                or not val.is_unit_consistent
                or val.exceeds_diffusion_limit
                or val.invalid_temperature
                or not val.speciation_consistent
                or val.ph_pka_swap_suspected
                or len(unresolved_errors) > 0
            )

            if is_rejected:
                all_flags = list(dict.fromkeys([*error_flags, *unresolved_errors]))
                all_msgs = [*diagnostics, *val.validation_warnings]
                verdict: Literal["REJECTED_HALLUCINATION", "REJECTED_PHYSICS_VIOLATION"] = (
                    "REJECTED_HALLUCINATION" if not val.is_valid_structure else "REJECTED_PHYSICS_VIOLATION"
                )
                report = ChemAuditReport(
                    record_id=rec.record_id,
                    status="FLAGGED_ERROR",
                    extractor_confidence=0.72,
                    calibrated_confidence=0.06,
                    prose_corroborated=prose_corroborated,
                    structure_verified=val.is_valid_structure,
                    unit_and_log_verified=val.is_unit_consistent,
                    physics_bounds_verified=not (val.exceeds_diffusion_limit or val.invalid_temperature),
                    speciation_verified=val.speciation_consistent,
                    repairs_applied=repairs,
                    error_flags=all_flags,
                    diagnostic_messages=all_msgs,
                )
                rec.audit_report = report
                rec.audit_log = CrossCheckAuditLog(
                    record_id=rec.record_id,
                    extractor_confidence=0.72,
                    auditor_verdict=verdict,
                    prose_cross_checked=pm is not None,
                    speciation_resolved=val.speciation_check is not None and val.speciation_consistent,
                    resolved_species_form=rec.species_form,
                    corrections_applied=repairs,
                    rejection_reasons=all_msgs,
                    calibrated_confidence=0.06,
                )
                rejected.append(rec)
                reports.append(report)
            else:
                conf = 0.80
                if val.is_unit_consistent:
                    conf += 0.06
                if rec.reported_log10_k is not None:
                    conf += 0.04
                if prose_corroborated:
                    conf += 0.06
                if val.speciation_check is not None and val.speciation_consistent:
                    conf += 0.03
                if repairs:
                    conf -= 0.03
                conf = round(min(0.99, max(0.50, conf)), 3)

                status_val: Literal["VERIFIED", "AUTO_REPAIRED"] = (
                    "AUTO_REPAIRED" if repairs else "VERIFIED"
                )
                auditor_v: Literal["VERIFIED", "CORRECTED"] = (
                    "CORRECTED" if repairs else "VERIFIED"
                )
                msgs = list(diagnostics)
                if val.speciation_note:
                    msgs.append(val.speciation_note)
                if not msgs:
                    msgs.append("All RDKit structure, unit/log, physical bound, and provenance checks passed.")

                report = ChemAuditReport(
                    record_id=rec.record_id,
                    status=status_val,
                    extractor_confidence=0.78,
                    calibrated_confidence=conf,
                    prose_corroborated=prose_corroborated,
                    structure_verified=True,
                    unit_and_log_verified=True,
                    physics_bounds_verified=True,
                    speciation_verified=True,
                    repairs_applied=repairs,
                    error_flags=list(dict.fromkeys(error_flags)),
                    diagnostic_messages=msgs,
                )
                rec.audit_report = report
                rec.audit_log = CrossCheckAuditLog(
                    record_id=rec.record_id,
                    extractor_confidence=0.78,
                    auditor_verdict=auditor_v,
                    prose_cross_checked=pm is not None,
                    speciation_resolved=val.speciation_check is not None,
                    resolved_species_form=rec.species_form,
                    corrections_applied=repairs,
                    calibrated_confidence=conf,
                )
                accepted.append(rec)
                reports.append(report)

        # Step 4: Cross-candidate group consistency check & deduplication keyed by (compound, oxidant, pH, T)
        # Catches unresolved table-vs-prose conflicts even when an LLM proposes BOTH candidates (e.g. DOC_048)
        # and merges agreeing table+prose duplicate extractions into one canonical record with secondary prose span!
        if len(candidates) > 1:
            accepted, rejected, reports = self._reconcile_candidate_groups(
                accepted, rejected, reports
            )

        return ExtractionRunOutput(
            doc_id=doc_id,
            pipeline_mode="full",
            accepted_records=accepted,
            rejected_records=rejected,
            all_candidates=candidates,
            audit_reports=reports,
        )

    def _reconcile_candidate_groups(
        self,
        accepted: List[ReactionKineticsRecord],
        rejected: List[ReactionKineticsRecord],
        reports: List[ChemAuditReport],
    ) -> Tuple[List[ReactionKineticsRecord], List[ReactionKineticsRecord], List[ChemAuditReport]]:
        """Group candidates by (compound, oxidant, pH, T): reject conflicting groups and dedup agreeing pairs.

        A candidate with unspecified `ph=None` (e.g. a prose mention omitting pH) is merged into a
        same-(compound, oxidant, T) group ONLY if that document contains a unique compatible pH cluster
        for that compound and oxidant, preserving multi-pH tables completely intact.
        """
        all_recs = accepted + rejected
        by_comp_ox_t: Dict[Tuple[str, str, Optional[float]], List[ReactionKineticsRecord]] = defaultdict(list)
        for r in all_recs:
            t_b = round(r.temperature_c, 0) if math.isfinite(r.temperature_c) else None
            by_comp_ox_t[(self._canonical_comp_key(r.compound_name), r.oxidant, t_b)].append(r)

        groups: List[List[ReactionKineticsRecord]] = []
        for _, bucket in by_comp_ox_t.items():
            ph_clusters: Dict[float, List[ReactionKineticsRecord]] = {}
            no_ph_recs: List[ReactionKineticsRecord] = []
            for r in bucket:
                if r.ph is None or not math.isfinite(r.ph):
                    no_ph_recs.append(r)
                else:
                    matched_ph = next((pk for pk in ph_clusters if abs(pk - r.ph) <= 0.25), None)
                    if matched_ph is None:
                        ph_clusters[round(r.ph, 1)] = [r]
                    else:
                        ph_clusters[matched_ph].append(r)

            if no_ph_recs:
                if len(ph_clusters) == 1:
                    only_key = next(iter(ph_clusters))
                    ph_clusters[only_key].extend(no_ph_recs)
                else:
                    groups.append(no_ph_recs)
            groups.extend(ph_clusters.values())

        accepted_ids = {r.record_id for r in accepted}
        final_accepted: List[ReactionKineticsRecord] = []
        final_rejected: List[ReactionKineticsRecord] = list(rejected)
        report_by_id: Dict[str, ChemAuditReport] = {rep.record_id: rep for rep in reports}
        handled_ids = set()

        for grp in groups:
            if len(grp) < 2:
                for r in grp:
                    if r.record_id in accepted_ids:
                        final_accepted.append(r)
                    handled_ids.add(r.record_id)
                continue

            grp_accepted = [r for r in grp if r.record_id in accepted_ids]
            grp_rejected = [r for r in grp if r.record_id not in accepted_ids]

            has_conflict_rejection = any(
                r.audit_report is not None and "UNRESOLVED_TABLE_PROSE_CONFLICT" in r.audit_report.error_flags
                for r in grp_rejected
            )

            # Check pairwise rate disagreement among all accepted candidates in the same (compound, oxidant, pH, T) group
            has_internal_conflict = False
            if len(grp_accepted) >= 2:
                valid_logs = [
                    math.log10(r.standardized_k)
                    for r in grp_accepted
                    if math.isfinite(r.standardized_k) and r.standardized_k > 0.0
                ]
                if len(valid_logs) >= 2 and (max(valid_logs) - min(valid_logs)) > self.validator.log_k_tolerance:
                    has_internal_conflict = True

            # Also check if any accepted candidate disagrees with a rejected candidate flagged for table-prose conflict
            if has_conflict_rejection or has_internal_conflict:
                for r in grp_accepted:
                    msg = (
                        f"Unresolved intra-document conflict for {r.compound_name} ({r.oxidant}, "
                        f"pH={r.ph}, T={r.temperature_c} °C) across multiple extracted spans."
                    )
                    rep = ChemAuditReport(
                        record_id=r.record_id,
                        status="FLAGGED_ERROR",
                        extractor_confidence=0.72,
                        calibrated_confidence=0.06,
                        prose_corroborated=False,
                        structure_verified=bool(r.validation and r.validation.is_valid_structure),
                        unit_and_log_verified=bool(r.validation and r.validation.is_unit_consistent),
                        physics_bounds_verified=bool(
                            r.validation
                            and not r.validation.exceeds_diffusion_limit
                            and not r.validation.invalid_temperature
                        ),
                        speciation_verified=bool(r.validation and r.validation.speciation_consistent),
                        repairs_applied=list(r.audit_report.repairs_applied) if r.audit_report else [],
                        error_flags=list(
                            dict.fromkeys(
                                [
                                    *(r.audit_report.error_flags if r.audit_report else []),
                                    "UNRESOLVED_TABLE_PROSE_CONFLICT",
                                ]
                            )
                        ),
                        diagnostic_messages=[
                            *(r.audit_report.diagnostic_messages if r.audit_report else []),
                            msg,
                        ],
                    )
                    r.audit_report = rep
                    r.audit_log = CrossCheckAuditLog(
                        record_id=r.record_id,
                        extractor_confidence=0.72,
                        auditor_verdict="REJECTED_PHYSICS_VIOLATION",
                        prose_cross_checked=True,
                        speciation_resolved=bool(
                            r.validation and r.validation.speciation_check and r.validation.speciation_consistent
                        ),
                        resolved_species_form=r.species_form,
                        corrections_applied=rep.repairs_applied,
                        rejection_reasons=[msg],
                        calibrated_confidence=0.06,
                    )
                    report_by_id[r.record_id] = rep
                    final_rejected.append(r)
                    handled_ids.add(r.record_id)
                continue

            if not grp_accepted:
                continue

            # All accepted candidates in this (compound, oxidant, pH, T) group agree within tolerance -> deduplicate!
            def _rank_primary(rec: ReactionKineticsRecord) -> Tuple[int, int, int, float]:
                return (
                    1 if _is_table_candidate(rec) else 0,
                    1 if rec.reported_log10_k is not None else 0,
                    1 if (rec.k_ha is not None and rec.k_a_minus is not None) else 0,
                    rec.audit_report.calibrated_confidence if rec.audit_report else 0.0,
                )

            ordered = sorted(grp_accepted, key=_rank_primary, reverse=True)
            primary = ordered[0]
            for dup in ordered[1:]:
                if primary.prose_evidence is None and not _spans_overlap(primary.evidence, dup.evidence):
                    primary.prose_evidence = dup.evidence
                    if primary.audit_report is not None:
                        primary.audit_report.prose_corroborated = True
                        primary.audit_report.calibrated_confidence = round(
                            min(0.99, primary.audit_report.calibrated_confidence + 0.03), 3
                        )
                report_by_id.pop(dup.record_id, None)
                handled_ids.add(dup.record_id)
            final_accepted.append(primary)
            handled_ids.add(primary.record_id)

        # Preserve original ordering of accepted and reports
        order_idx = {r.record_id: i for i, r in enumerate(all_recs)}
        final_accepted.sort(key=lambda r: order_idx.get(r.record_id, 0))
        final_rejected.sort(key=lambda r: order_idx.get(r.record_id, 0))
        final_reports = [
            report_by_id[r.record_id]
            for r in all_recs
            if r.record_id in report_by_id
        ]
        return final_accepted, final_rejected, final_reports
