"""Evaluate Real Multi-Family Live-LLM Literature Extraction x Domain-Physics Verification.

Evaluates three independent LLM families (`deepseek-flash`, `qwen3.8-flash`, `glm-5.3-flash`)
via `/v1/messages` across TWO benchmarks:
  1. `data/benchmark_corpus.json` (48 diagnostic excerpts, 80 target records, 18 traps)
  2. `data/published_literature_benchmark.json` (16 out-of-lexicon published-kinetics excerpts,
     32 unseen target compounds with 0% overlap with `REFERENCE_COMPOUNDS`, 6 traps, evaluated
     strictly with `strict_zero_registry=True`!)

Critically separates FOUR stages so pure LLM verification is NEVER confounded with deterministic
table-parser record injection:
  - Stage 1 (`raw_llm`): Raw Single-Pass LLM JSON output (unfiltered)
  - Stage 2 (`llm_rdkit`): Pure LLM + RDKit Valence/Sanitization/InChIKey Gate (no parser fallback)
  - Stage 3 (`llm_pure_auditor`): Pure LLM + RDKit + ChemLit Domain-Physics Auditor (unit conversion,
    log10(k) parity, Smoluchowski bound, speciation & prose swap check — ZERO parser record injection!)
  - Stage 4 (`llm_hybrid_miner`): Hybrid (LLM + Deterministic Table/Footnote/Prose Reconciler + Auditor)

All live responses (including `stop_reason` and token usage, with zero credentials or URLs) are
persisted in `results/live_llm_extraction_traces.jsonl` for 100% offline replay (`--cached-only`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemlit_miner.chem_validator import lookup_reference_compound
from chemlit_miner.cross_verifier import CrossVerificationEngine
from chemlit_miner.parser import ScientificKineticsParser, normalize_oxidant
from chemlit_miner.schema import EvidenceSpan, ReactionKineticsRecord
from scripts.run_evaluation import canonical_name, record_matches_gold, record_matches_trap


PROMPT_VERSION = "v2_strict_json_schema"

EXTRACTION_SYSTEM_PROMPT = (
    "You are an expert environmental chemistry data extraction engine. "
    "Output ONLY a valid raw JSON object matching the requested schema, with no Markdown tables or commentary."
)

SCHEMA_INSTRUCTION = (
    "Extract all reported bimolecular aqueous oxidation reaction rate constants from the scientific excerpt below.\n"
    "IMPORTANT: Return ONLY a single valid JSON object (no Markdown pipe tables, no prose) with this exact schema:\n"
    '{"records": [{"compound_name": "string", "raw_smiles": "string or null", '
    '"oxidant": "O3" | "•OH" | "SO4•-" | "ClO•", '
    '"inequality": "<" | "<=" | ">" | ">=" | null, '
    '"k_value": number, "k_units": "exact unit string from table/header/footnote (e.g. M^-1 s^-1, mM^-1 s^-1, M^-1 min^-1, min^-1)", '
    '"standardized_k_M_inv_s_inv": number, "reported_log10_k": number | null, '
    '"ph": number | null, "pka": number | null, "k_ha": number | null, "k_a_minus": number | null, '
    '"temperature_c": number, "verbatim_quote": "exact substring copied verbatim from the excerpt"}]}'
)


def _extract_json_obj(raw: str) -> Dict[str, Any]:
    txt = raw.strip()
    fenced = re.findall(r"```(?:json)?\s*\n?(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    for cand in fenced[::-1] + [txt]:
        cand = cand.strip()
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
            if isinstance(obj, list):
                return {"records": obj}
        except Exception:
            pass
        idx_l = cand.find("{")
        idx_r = cand.rfind("}")
        if 0 <= idx_l < idx_r:
            try:
                obj = json.loads(cand[idx_l : idx_r + 1])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return {}


class LiveMessagesClient:
    """Zero-dependency `/v1/messages` client with thread-safe JSONL trace caching."""

    def __init__(self, api_key: str, base_url: str, trace_path: Path) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.trace_path = trace_path
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        if self.trace_path.exists():
            for ln in self.trace_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    self._cache[rec["call_key"]] = rec

    @staticmethod
    def _key(model: str, doc_id: str, text: str) -> str:
        raw = f"{PROMPT_VERSION}|{model}|{doc_id}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def extract_doc(self, model: str, doc_id: str, text: str) -> Dict[str, Any]:
        ck = self._key(model, doc_id, text)
        with self._lock:
            hit = self._cache.get(ck)
        if hit is not None and hit.get("raw_response", "").strip():
            return hit

        if not self.api_key:
            raise RuntimeError(
                f"Cache miss for ({model}, {doc_id}). Set CHEMLIT_API_KEY / CROSSVERIFY_API_KEY for live extraction."
            )

        url = (
            self.base_url + "/messages"
            if self.base_url.endswith("/v1")
            else self.base_url + "/v1/messages"
        )
        user_msg = f"{SCHEMA_INSTRUCTION}\n\n### Excerpt ({doc_id})\n{text}"
        max_tok = 8192 if model.startswith("glm") else 4096
        payload: Dict[str, Any] = {
            "model": model,
            "max_tokens": max_tok,
            "temperature": 0.0,
            "system": EXTRACTION_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_msg}],
        }
        if not model.startswith("glm"):
            payload["thinking"] = {"type": "disabled"}
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
            "anthropic-version": "2023-06-01",
            "User-Agent": "ChemLitKineticsMiner/0.3",
        }
        last_err: Optional[Exception] = None
        for attempt in range(6):
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(
                    url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
                )
                with urllib.request.urlopen(req, timeout=80.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                blocks = body.get("content", [])
                out_txt = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
                usage = body.get("usage", {})
                in_tok = int(usage.get("input_tokens", 0))
                out_tok = int(usage.get("output_tokens", 0))
                stop_reason = str(body.get("stop_reason") or "end_turn")
                rec = {
                    "call_key": ck,
                    "prompt_version": PROMPT_VERSION,
                    "doc_id": doc_id,
                    "model": model,
                    "max_tokens": max_tok,
                    "stop_reason": stop_reason,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                    "latency_ms": lat_ms,
                    "raw_response": out_txt,
                }
                with self._lock:
                    self._cache[ck] = rec
                    with self.trace_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return rec
            except Exception as exc:
                last_err = exc
                time.sleep(2.4 * (attempt + 1))
        raise RuntimeError(f"Live LLM call failed for ({model}, {doc_id}): {last_err}")


def _bind_evidence_span(doc_id: str, source_text: str, quote_hint: str, cname: str = "") -> EvidenceSpan:
    q = (quote_hint or "").strip()
    if q and q in source_text:
        idx = source_text.index(q)
        return EvidenceSpan(
            doc_id=doc_id,
            page_num=1,
            locator="LLM Verbatim Span",
            char_start=idx,
            char_end=idx + len(q),
            verbatim_quote=q,
        )
    # Check single-line normalized whitespace match or exact line containing compound_name
    if cname.strip():
        for line in source_text.splitlines():
            ls = line.strip()
            if ls and cname.lower() in ls.lower():
                idx = source_text.index(ls)
                return EvidenceSpan(
                    doc_id=doc_id,
                    page_num=1,
                    locator="Source Line Match",
                    char_start=idx,
                    char_end=idx + len(ls),
                    verbatim_quote=ls,
                )
    return EvidenceSpan(
        doc_id=doc_id,
        page_num=1,
        locator="Unverified Span",
        char_start=0,
        char_end=0,
        verbatim_quote=q or "[missing quote]",
    )


def _llm_json_to_candidates(
    doc_id: str,
    source_text: str,
    raw_resp: str,
    strict_zero_registry: bool = False,
) -> List[ReactionKineticsRecord]:
    parsed = _extract_json_obj(raw_resp)
    raw_list = parsed.get("records", [])
    if not isinstance(raw_list, list):
        return []
    out: List[ReactionKineticsRecord] = []
    for idx, item in enumerate(raw_list, start=1):
        if not isinstance(item, dict):
            continue
        cname = str(item.get("compound_name") or "").strip()
        if not cname:
            continue
        ox = normalize_oxidant(str(item.get("oxidant") or "")) or "O3"
        try:
            k_val = float(item.get("k_value", 0.0) or 0.0)
        except Exception:
            continue
        k_units = str(item.get("k_units") or "M^-1 s^-1").strip()
        try:
            std_k = float(item.get("standardized_k_M_inv_s_inv") or k_val)
        except Exception:
            std_k = k_val
        ineq = item.get("inequality")
        if ineq not in ("<", "<=", ">", ">=", "~"):
            ineq = None

        def _opt_float(key: str) -> Optional[float]:
            v = item.get(key)
            if v is None or v == "":
                return None
            try:
                return float(v)
            except Exception:
                return None

        temp_c = _opt_float("temperature_c")
        temp_defaulted = temp_c is None
        if temp_c is None:
            temp_c = 20.0
        ref = None if strict_zero_registry else lookup_reference_compound(cname)
        c_class = ref.compound_class if ref else "Phenols"
        raw_smi = item.get("raw_smiles")
        raw_smi_str = str(raw_smi).strip() if raw_smi not in (None, "", "null", "None") else None
        ev = _bind_evidence_span(doc_id, source_text, str(item.get("verbatim_quote") or ""), cname)
        out.append(
            ReactionKineticsRecord(
                record_id=f"{doc_id}_LLM_{idx:02d}",
                doc_id=doc_id,
                compound_name=cname,
                compound_class=c_class,
                raw_smiles=raw_smi_str,
                oxidant=ox,
                raw_k_string=f"{k_val} {k_units}",
                inequality=ineq,
                k_value=k_val,
                k_units=k_units,
                standardized_k=std_k,
                reported_log10_k=_opt_float("reported_log10_k"),
                ph=_opt_float("ph"),
                pka=_opt_float("pka"),
                k_ha=_opt_float("k_ha"),
                k_a_minus=_opt_float("k_a_minus"),
                temperature_c=temp_c,
                temperature_k=round(temp_c + 273.15, 4),
                temperature_defaulted=temp_defaulted,
                evidence=ev,
            )
        )
    return out


def _name_key(name: str, strict_zero_registry: bool) -> str:
    if strict_zero_registry:
        return name.strip().lower()
    return canonical_name(name).lower()


def _record_matches_gold_mode(
    rec: ReactionKineticsRecord,
    gold: Dict[str, Any],
    strict_zero_registry: bool,
) -> bool:
    if strict_zero_registry:
        if rec.compound_name.strip().lower() != gold["compound_name"].strip().lower():
            return False
        # Under strict_zero_registry, require valid InChIKey or valid raw_smiles matching gold!
        if rec.inchikey is not None:
            if rec.inchikey != gold["inchikey"]:
                return False
        elif rec.raw_smiles:
            from rdkit import Chem

            mol = Chem.MolFromSmiles(rec.raw_smiles)
            if mol is None or Chem.MolToInchiKey(mol) != gold["inchikey"]:
                return False
        else:
            return False
        if rec.oxidant != gold["oxidant"]:
            return False
        if (rec.inequality or None) != (gold.get("inequality") or None):
            return False
        import math

        if not (math.isfinite(rec.standardized_k) and rec.standardized_k > 0 and gold["standardized_k"] > 0):
            return False
        if abs(math.log10(rec.standardized_k) - math.log10(gold["standardized_k"])) > 0.05:
            return False
        if gold["ph"] is not None:
            if rec.ph is None or not math.isclose(rec.ph, gold["ph"], rel_tol=0, abs_tol=0.20):
                return False
        if not math.isclose(rec.temperature_c, gold["temperature_c"], rel_tol=0, abs_tol=1.0):
            return False
        return True
    return record_matches_gold(rec, gold)


def evaluate_llm_model(
    model_name: str,
    documents: List[Dict[str, Any]],
    traces: Dict[str, Dict[str, Any]],
    *,
    strict_zero_registry: bool = False,
) -> Dict[str, Any]:
    """Evaluate 4 progressive verification stages on genuine live LLM outputs."""
    parser = ScientificKineticsParser(enable_ocr_repair=True, parse_footnotes=True, extract_prose_standalone=True)
    full_engine = CrossVerificationEngine(mode="full", strict_zero_registry=strict_zero_registry)

    stage_specs = [
        ("raw_llm", f"1. Raw Single-Pass LLM ({model_name})"),
        ("llm_rdkit", f"2. Pure {model_name} + RDKit Gate"),
        ("llm_pure_auditor", f"3. Pure {model_name} + RDKit + Physics Auditor (No Parser Fallback)"),
        ("llm_hybrid_miner", f"4. Hybrid ({model_name} + Deterministic Parser + Physics Auditor)"),
    ]

    stage_results: Dict[str, Any] = {}
    for stage_key, stage_label in stage_specs:
        tp = fp = fn = total_gold = total_accepted = 0
        total_traps = traps_rejected = traps_proposed = traps_caught_when_proposed = 0

        for doc in documents:
            doc_id = doc["doc_id"]
            text = doc["text"]
            gold_list = doc["gold_records"]
            trap_list = doc["injected_traps"]
            total_gold += len(gold_list)

            raw_resp = traces[doc_id]["raw_response"]
            llm_cands = _llm_json_to_candidates(
                doc_id, text, raw_resp, strict_zero_registry=strict_zero_registry
            )

            if stage_key == "raw_llm":
                accepted = llm_cands
            elif stage_key == "llm_rdkit":
                accepted = full_engine._run_rdkit_gate(
                    text, doc_id, copy.deepcopy(llm_cands)
                ).accepted_records
            elif stage_key == "llm_pure_auditor":
                # STRICT PURE-LLM AUDITOR: ZERO deterministic candidate injection!
                # Only prose mentions are passed for prose-vs-LLM verification.
                _, prose_mentions = parser.parse_document(text=text, doc_id=doc_id, page_num=1)
                accepted = full_engine._run_full_dual_audit(
                    text, doc_id, copy.deepcopy(llm_cands), prose_mentions
                ).accepted_records
            else:
                # Stage 4: Explicit Hybrid (LLM + Deterministic Table/Footnote/Prose Reconciler)
                det_cands, prose_mentions = parser.parse_document(text=text, doc_id=doc_id, page_num=1)
                det_by_key = {
                    (_name_key(r.compound_name, strict_zero_registry), r.oxidant): r
                    for r in det_cands
                }
                merged_cands: List[ReactionKineticsRecord] = []
                seen_keys = set()
                for lc in copy.deepcopy(llm_cands):
                    k_pair = (_name_key(lc.compound_name, strict_zero_registry), lc.oxidant)
                    first_for_key = k_pair not in seen_keys
                    seen_keys.add(k_pair)
                    if k_pair in det_by_key:
                        dr = det_by_key[k_pair]
                        if not lc.evidence.verify_against_source(text):
                            if first_for_key:
                                merged_cands.append(dr)
                            continue
                        if dr.k_units != "M^-1 s^-1" and lc.k_units == "M^-1 s^-1":
                            lc.k_units = dr.k_units
                        if lc.k_ha is None:
                            lc.k_ha = dr.k_ha
                        if lc.k_a_minus is None:
                            lc.k_a_minus = dr.k_a_minus
                        if lc.reported_log10_k is None:
                            lc.reported_log10_k = dr.reported_log10_k
                    merged_cands.append(lc)

                for k_pair, dr in det_by_key.items():
                    if k_pair not in seen_keys:
                        merged_cands.append(dr)
                        seen_keys.add(k_pair)
                for pm in prose_mentions:
                    if pm.parsed_rate is not None and pm.oxidant is not None:
                        pk = (_name_key(pm.compound_name, strict_zero_registry), pm.oxidant)
                        if pk not in seen_keys:
                            defaults = {
                                "temperature_c": merged_cands[0].temperature_c if merged_cands else 20.0,
                                "water_matrix": "phosphate_buffer",
                            }
                            merged_cands.append(
                                parser._prose_mention_to_record(
                                    pm, doc_id=doc_id, rec_idx=len(merged_cands) + 1, defaults=defaults
                                )
                            )
                            seen_keys.add(pk)

                accepted = full_engine._run_full_dual_audit(
                    text, doc_id, merged_cands, prose_mentions
                ).accepted_records

            total_accepted += len(accepted)
            matched_g = set()
            for rec in accepted:
                hit_i = None
                for gi, g in enumerate(gold_list):
                    if gi not in matched_g and _record_matches_gold_mode(rec, g, strict_zero_registry):
                        hit_i = gi
                        break
                if hit_i is not None:
                    tp += 1
                    matched_g.add(hit_i)
                else:
                    fp += 1
            fn += len(gold_list) - len(matched_g)

            for trap in trap_list:
                total_traps += 1
                was_prop = any(record_matches_trap(r, trap) for r in llm_cands)
                leaked = any(record_matches_trap(r, trap) for r in accepted)
                if not leaked:
                    traps_rejected += 1
                if was_prop:
                    traps_proposed += 1
                    if not leaked:
                        traps_caught_when_proposed += 1

        prec = tp / max(1, tp + fp)
        rec_rate = tp / max(1, total_gold)
        f1 = (2 * prec * rec_rate / (prec + rec_rate)) if (prec + rec_rate) > 0 else 0.0
        stage_results[stage_key] = {
            "label": stage_label,
            "precision": round(prec, 4),
            "recall": round(rec_rate, 4),
            "f1": round(f1, 4),
            "fp_contamination_rate": round(fp / max(1, total_accepted), 4),
            "trap_absence_rate": round(traps_rejected / max(1, total_traps), 4),
            "traps_absent_from_accepted": traps_rejected,
            "total_traps": total_traps,
            "traps_proposed_by_llm": traps_proposed,
            "traps_blocked_by_gate": traps_caught_when_proposed,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    mean_tok = sum(t["total_tokens"] for t in traces.values()) / max(1, len(traces))
    parseable = sum(
        isinstance(_extract_json_obj(t["raw_response"]).get("records"), list)
        for t in traces.values()
    )
    truncated = sum(t.get("stop_reason") == "max_tokens" for t in traces.values())
    return {
        "model": model_name,
        "num_evaluated_excerpts": len(traces),
        "responses_with_records_array": parseable,
        "truncated_responses": truncated,
        "mean_tokens_per_excerpt": round(mean_tok, 1),
        "stages": stage_results,
    }


def evaluate_deterministic_suite(
    documents: List[Dict[str, Any]],
    *,
    strict_zero_registry: bool,
) -> Dict[str, Any]:
    out_modes: Dict[str, Any] = {}
    for mode in ("baseline", "rdkit_gate", "full"):
        eng = CrossVerificationEngine(mode=mode, strict_zero_registry=strict_zero_registry)
        tp = fp = fn = total_gold = total_accepted = total_traps = traps_rejected = 0
        for doc in documents:
            res = eng.run(doc["text"], doc_id=doc["doc_id"], page_num=1)
            accepted = res.accepted_records
            gold_list = doc["gold_records"]
            total_gold += len(gold_list)
            total_accepted += len(accepted)
            matched_g = set()
            for r in accepted:
                hit_i = None
                for gi, g in enumerate(gold_list):
                    if gi not in matched_g and _record_matches_gold_mode(r, g, strict_zero_registry):
                        hit_i = gi
                        break
                if hit_i is not None:
                    tp += 1
                    matched_g.add(hit_i)
                else:
                    fp += 1
            fn += len(gold_list) - len(matched_g)
            for trap in doc["injected_traps"]:
                total_traps += 1
                if not any(record_matches_trap(r, trap) for r in accepted):
                    traps_rejected += 1
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, total_gold)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        out_modes[mode] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fp_contamination_rate": round(fp / max(1, total_accepted), 4),
            "traps_absent_from_accepted": traps_rejected,
            "total_traps": total_traps,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return out_modes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cached-only",
        action="store_true",
        help="Score only excerpts with saved v2 JSON calls; never contact a provider.",
    )
    args = ap.parse_args()
    api_key = "" if args.cached_only else (os.environ.get("CHEMLIT_API_KEY") or os.environ.get("CROSSVERIFY_API_KEY") or "")
    base_url = os.environ.get("CHEMLIT_BASE_URL") or os.environ.get("CROSSVERIFY_BASE_URL") or "https://api.anthropic.com"

    corpus_docs = json.loads((ROOT / "data" / "benchmark_corpus.json").read_text(encoding="utf-8"))["documents"]
    holdout_path = ROOT / "data" / "published_literature_benchmark.json"
    holdout_docs = json.loads(holdout_path.read_text(encoding="utf-8"))["documents"] if holdout_path.exists() else []

    trace_path = ROOT / "results" / "live_llm_extraction_traces.jsonl"
    client = LiveMessagesClient(api_key=api_key, base_url=base_url, trace_path=trace_path)

    models = ["deepseek-flash", "qwen3.8-flash", "glm-5.3-flash"]
    all_docs = corpus_docs + holdout_docs
    traces_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in models}

    if args.cached_only:
        for m in models:
            for d in all_docs:
                ck = client._key(m, d["doc_id"], d["text"])
                if ck in client._cache:
                    traces_by_model[m][d["doc_id"]] = client._cache[ck]
    else:
        jobs = [(m, d["doc_id"], d["text"]) for m in models for d in all_docs]
        print(f"[ChemLit Live] Executing {len(jobs)} total extraction calls across {len(models)} model families...")
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(client.extract_doc, m, did, txt): (m, did) for m, did, txt in jobs}
            for fut in concurrent.futures.as_completed(futs):
                m, did = futs[fut]
                traces_by_model[m][did] = fut.result()
                done += 1
                if done % 24 == 0 or done == len(jobs):
                    print(f"  Completed {done}/{len(jobs)} live calls...")

    paired_48 = [d for d in corpus_docs if all(d["doc_id"] in traces_by_model[m] for m in models)]
    paired_16 = [d for d in holdout_docs if all(d["doc_id"] in traces_by_model[m] for m in models)]

    eval_48 = [
        evaluate_llm_model(
            m,
            paired_48,
            {d["doc_id"]: traces_by_model[m][d["doc_id"]] for d in paired_48},
            strict_zero_registry=False,
        )
        for m in models
    ]
    eval_48_zero_reg = [
        evaluate_llm_model(
            m,
            paired_48,
            {d["doc_id"]: traces_by_model[m][d["doc_id"]] for d in paired_48},
            strict_zero_registry=True,
        )
        for m in models
    ]
    eval_16 = (
        [
            evaluate_llm_model(
                m,
                paired_16,
                {d["doc_id"]: traces_by_model[m][d["doc_id"]] for d in paired_16},
                strict_zero_registry=True,
            )
            for m in models
        ]
        if paired_16
        else []
    )

    # Compute excerpt-cluster paired bootstrap 95% CIs and Holm-adjusted Wilcoxon p-values
    import numpy as np
    from scipy.stats import wilcoxon

    def _per_doc_counts(m_name: str, docs_list: List[Dict[str, Any]], zero_reg: bool) -> Dict[str, List[Tuple[int, int, int]]]:
        eng_full = CrossVerificationEngine(mode="full", strict_zero_registry=zero_reg)
        parser = eng_full.parser
        per_stage: Dict[str, List[Tuple[int, int, int]]] = {"raw_llm": [], "llm_rdkit": [], "llm_pure_auditor": []}
        for doc in docs_list:
            did = doc["doc_id"]
            txt = doc["text"]
            raw_txt = traces_by_model[m_name][did]["raw_response"]
            cands = _llm_json_to_candidates(did, txt, raw_txt, strict_zero_registry=zero_reg)
            _, prose_mentions = parser.parse_document(text=txt, doc_id=did, page_num=1)
            stage_map = {
                "raw_llm": cands,
                "llm_rdkit": eng_full._run_rdkit_gate(txt, did, copy.deepcopy(cands)).accepted_records,
                "llm_pure_auditor": eng_full._run_full_dual_audit(txt, did, copy.deepcopy(cands), prose_mentions).accepted_records,
            }
            gold_list = doc["gold_records"]
            for sk, acc in stage_map.items():
                mg = set()
                tp_d = fp_d = 0
                for rec in acc:
                    hi = None
                    for gi, g in enumerate(gold_list):
                        if gi not in mg and _record_matches_gold_mode(rec, g, zero_reg):
                            hi = gi
                            break
                    if hi is not None:
                        tp_d += 1
                        mg.add(hi)
                    else:
                        fp_d += 1
                fn_d = len(gold_list) - len(mg)
                per_stage[sk].append((tp_d, fp_d, fn_d))
        return per_stage

    rng_b = np.random.default_rng(2026)
    paired_contrasts = []
    for m_name in models:
        pdc = _per_doc_counts(m_name, paired_48, zero_reg=False)
        for s_hi, s_lo in (("llm_pure_auditor", "raw_llm"), ("llm_pure_auditor", "llm_rdkit")):
            arr_hi = np.asarray(pdc[s_hi], dtype=float)
            arr_lo = np.asarray(pdc[s_lo], dtype=float)
            n_d = len(arr_hi)
            idx_b = rng_b.integers(0, n_d, size=(10000, n_d))
            sum_hi = arr_hi[idx_b].sum(axis=1)
            sum_lo = arr_lo[idx_b].sum(axis=1)
            f1_hi_b = 2 * sum_hi[:, 0] / np.maximum(1.0, 2 * sum_hi[:, 0] + sum_hi[:, 1] + sum_hi[:, 2])
            f1_lo_b = 2 * sum_lo[:, 0] / np.maximum(1.0, 2 * sum_lo[:, 0] + sum_lo[:, 1] + sum_lo[:, 2])
            diff_pp = (f1_hi_b - f1_lo_b) * 100.0
            # Excerpt-level error count reduction (FP + FN) for paired Wilcoxon signed-rank test
            err_lo = arr_lo[:, 1] + arr_lo[:, 2]
            err_hi = arr_hi[:, 1] + arr_hi[:, 2]
            nz = err_lo != err_hi
            p_wil = float(wilcoxon(err_lo[nz], err_hi[nz]).pvalue) if np.any(nz) else 1.0
            false_rej_valid = int(sum(max(0, int(lo_tp - hi_tp)) for (lo_tp, _, _), (hi_tp, _, _) in zip(pdc[s_lo], pdc[s_hi])))
            paired_contrasts.append(
                {
                    "model": m_name,
                    "contrast": f"{s_hi}_vs_{s_lo}",
                    "delta_f1_pp_mean": round(float(diff_pp.mean()), 2),
                    "delta_f1_pp_95ci": [round(float(np.percentile(diff_pp, 2.5)), 2), round(float(np.percentile(diff_pp, 97.5)), 2)],
                    "mean_error_delta_per_doc": round(float((err_hi - err_lo).mean()), 3),
                    "valid_targets_lost": false_rej_valid,
                    "wilcoxon_p_raw": round(p_wil, 6),
                }
            )
    # Holm step-down adjustment across all 6 pre-specified contrasts
    ord_idx = sorted(range(len(paired_contrasts)), key=lambda i: paired_contrasts[i]["wilcoxon_p_raw"])
    run_max = 0.0
    for rnk, oi in enumerate(ord_idx):
        run_max = max(run_max, min(1.0, paired_contrasts[oi]["wilcoxon_p_raw"] * (len(paired_contrasts) - rnk)))
        paired_contrasts[oi]["wilcoxon_p_holm"] = round(run_max, 6)

    det_48_default = evaluate_deterministic_suite(corpus_docs, strict_zero_registry=False)
    det_48_zero_reg = evaluate_deterministic_suite(corpus_docs, strict_zero_registry=True)
    det_16_zero_reg = evaluate_deterministic_suite(holdout_docs, strict_zero_registry=True) if holdout_docs else {}

    out_json = {
        "benchmark": "ChemLit-Kinetics-Miner Multi-Family Live-LLM & Out-of-Lexicon Holdout Benchmark",
        "protocol": "Anthropic /v1/messages",
        "prompt_version": PROMPT_VERSION,
        "num_excerpts": len(corpus_docs),
        "num_paired_excerpts": len(paired_48),
        "paired_doc_ids": [d["doc_id"] for d in paired_48],
        "missing_doc_ids": {
            m: [d["doc_id"] for d in corpus_docs if d["doc_id"] not in traces_by_model[m]]
            for m in models
        },
        "models": eval_48,
        "models_48_strict_zero_registry": eval_48_zero_reg,
        "paired_stage_contrasts_48": paired_contrasts,
        "deterministic_zero_registry_ablation_48": {
            "with_reference_registry": det_48_default,
            "strict_zero_registry": det_48_zero_reg,
        },
        "published_unseen_holdout_16": {
            "num_excerpts": len(holdout_docs),
            "num_paired_excerpts": len(paired_16),
            "strict_zero_registry": True,
            "deterministic_modes": det_16_zero_reg,
            "models": eval_16,
        },
        "total_cached_llm_calls": len(client._cache),
    }
    out_path = ROOT / "results" / "live_llm_miner_benchmark.json"
    out_path.write_text(json.dumps(out_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ 48-EXCERPT DIAGNOSTIC SUITE ================")
    for es in eval_48:
        print(
            f"Model: {es['model']} | JSON valid: {es['responses_with_records_array']}/{es['num_evaluated_excerpts']} "
            f"| Truncated: {es['truncated_responses']} | Mean tok: {es['mean_tokens_per_excerpt']}"
        )
        for sv in es["stages"].values():
            print(
                f"  {sv['label']:70s} | P={sv['precision']*100:5.1f}% | R={sv['recall']*100:5.1f}% | "
                f"F1={sv['f1']*100:5.1f}% | Traps blocked={sv['traps_blocked_by_gate']}/{sv['traps_proposed_by_llm']} "
                f"(absent {sv['traps_absent_from_accepted']}/{sv['total_traps']})"
            )

    if eval_16:
        print("\n================ 16-EXCERPT UNSEEN PUBLISHED HOLDOUT (strict_zero_registry=True) ================")
        for mode_k, mv in det_16_zero_reg.items():
            print(
                f"  Deterministic [{mode_k:10s}] | P={mv['precision']*100:5.1f}% | R={mv['recall']*100:5.1f}% | "
                f"F1={mv['f1']*100:5.1f}% | Traps absent={mv['traps_absent_from_accepted']}/{mv['total_traps']}"
            )
        for es in eval_16:
            print(
                f"Model: {es['model']} | JSON valid: {es['responses_with_records_array']}/{es['num_evaluated_excerpts']} "
                f"| Truncated: {es['truncated_responses']}"
            )
            for sv in es["stages"].values():
                print(
                    f"  {sv['label']:70s} | P={sv['precision']*100:5.1f}% | R={sv['recall']*100:5.1f}% | "
                    f"F1={sv['f1']*100:5.1f}% | Traps blocked={sv['traps_blocked_by_gate']}/{sv['traps_proposed_by_llm']} "
                    f"(absent {sv['traps_absent_from_accepted']}/{sv['total_traps']})"
                )


if __name__ == "__main__":
    main()
