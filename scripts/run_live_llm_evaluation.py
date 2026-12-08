"""Evaluate Real Multi-Family Live-LLM Literature Extraction x Domain-Physics Verification.

Evaluates three independent LLM families (`deepseek-flash`, `qwen3.8-flash`, `glm-5.3-flash`)
via `/v1/messages` across TWO benchmarks:
  1. `data/benchmark_corpus.json` (48 diagnostic excerpts, 80 target records, 18 traps)
  2. `data/published_literature_benchmark.json` (16 out-of-lexicon published-kinetics excerpts,
     34 unseen target compounds with 0% overlap with the internal 56-compound `REFERENCE_COMPOUNDS`,
     6 traps, evaluated strictly with `strict_zero_registry=True`!)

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
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemlit_miner.cross_verifier import CrossVerificationEngine
from chemlit_miner.editorial_style import holm_adjust
from chemlit_miner.llm_extractor import (
    EXTRACTION_SYSTEM_PROMPT,
    PROMPT_VERSION,
    SCHEMA_INSTRUCTION,
    bind_evidence_span,
    extract_json_obj,
    llm_json_to_candidates,
)
from chemlit_miner.parser import ScientificKineticsParser
from chemlit_miner.schema import ReactionKineticsRecord
from scripts.run_evaluation import canonical_name, record_matches_gold, record_matches_trap

# Aliases retained for backwards compatibility with existing unit tests
_extract_json_obj = extract_json_obj
_bind_evidence_span = bind_evidence_span
_llm_json_to_candidates = llm_json_to_candidates


class LiveMessagesClient:
    """Zero-dependency `/v1/messages` client with thread-safe JSONL trace caching & transient-only retry."""

    RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}

    def __init__(self, api_key: str, base_url: str, trace_path: Path) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.trace_path = trace_path
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        if self.trace_path.exists():
            for line_no, ln in enumerate(self.trace_path.read_text(encoding="utf-8").splitlines(), start=1):
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    # Tolerate a truncated trailing JSONL line cleanly without crashing offline replay
                    print(f"[Warn] Skipping malformed JSONL trace line {line_no} in {self.trace_path}", file=sys.stderr)
                    continue
                if isinstance(rec, dict) and "call_key" in rec:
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
                f"Cache miss for ({model}, {doc_id}). Set CHEMLIT_API_KEY / CHEMLIT_LLM_API_KEY for live extraction."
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
            "anthropic-version": "2023-06-01",
            "User-Agent": "ChemLitKineticsMiner/0.4",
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
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code not in self.RETRYABLE_HTTP_CODES or attempt == 5:
                    raise RuntimeError(
                        f"Live LLM HTTP {exc.code} error for ({model}, {doc_id}): {exc}"
                    ) from exc
                time.sleep(2.4 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                if attempt == 5:
                    break
                time.sleep(2.4 * (attempt + 1))
            except Exception as exc:
                raise RuntimeError(f"Live LLM call failed for ({model}, {doc_id}): {exc}") from exc
        raise RuntimeError(f"Live LLM call failed for ({model}, {doc_id}): {last_err}")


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
    parser = ScientificKineticsParser(
        enable_ocr_repair=True,
        parse_footnotes=True,
        extract_prose_standalone=True,
        strict_zero_registry=strict_zero_registry,
    )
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
                merged_cands = full_engine.merge_hybrid_candidates(
                    text=text,
                    doc_id=doc_id,
                    llm_cands=llm_cands,
                    det_cands=det_cands,
                    prose_mentions=prose_mentions,
                )
                accepted = full_engine._run_full_dual_audit(
                    text, doc_id, merged_cands, prose_mentions
                ).accepted_records

            total_accepted += len(accepted)
            matched_g: Set[int] = set()
            unmatched_accepted: List[ReactionKineticsRecord] = []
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
                    unmatched_accepted.append(rec)
            fn += len(gold_list) - len(matched_g)

            unmatched_raw = [
                r
                for r in llm_cands
                if not any(_record_matches_gold_mode(r, g, strict_zero_registry) for g in gold_list)
            ]
            for trap in trap_list:
                total_traps += 1
                was_prop = any(record_matches_trap(r, trap) for r in unmatched_raw)
                leaked = any(record_matches_trap(r, trap) for r in unmatched_accepted)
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
            matched_g: Set[int] = set()
            unmatched_accepted: List[ReactionKineticsRecord] = []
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
                    unmatched_accepted.append(r)
            fn += len(gold_list) - len(matched_g)
            for trap in doc["injected_traps"]:
                total_traps += 1
                if not any(record_matches_trap(r, trap) for r in unmatched_accepted):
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


def compute_paired_stage_contrasts(
    models: List[str],
    docs_list: List[Dict[str, Any]],
    traces_by_model: Dict[str, Dict[str, Dict[str, Any]]],
    *,
    zero_reg: bool,
    seed: int = 2026,
    n_boot: int = 10000,
) -> List[Dict[str, Any]]:
    """Compute excerpt-paired micro-F1 observed deltas, shared cluster bootstrap 95% CIs,
    unrounded float64 Holm-adjusted Wilcoxon signed-rank & exact two-sided sign tests,
    and exact per-target valid-target loss counts.
    """
    import numpy as np
    from scipy.stats import binomtest, wilcoxon

    if not docs_list:
        return []

    def _per_doc_eval(
        m_name: str,
    ) -> Tuple[Dict[str, List[Tuple[int, int, int]]], Dict[str, List[Set[int]]]]:
        eng_full = CrossVerificationEngine(mode="full", strict_zero_registry=zero_reg)
        parser = eng_full.parser
        per_counts: Dict[str, List[Tuple[int, int, int]]] = {
            "raw_llm": [],
            "llm_rdkit": [],
            "llm_pure_auditor": [],
        }
        per_gold_sets: Dict[str, List[Set[int]]] = {
            "raw_llm": [],
            "llm_rdkit": [],
            "llm_pure_auditor": [],
        }
        for doc in docs_list:
            did = doc["doc_id"]
            txt = doc["text"]
            raw_txt = traces_by_model[m_name][did]["raw_response"]
            cands = _llm_json_to_candidates(did, txt, raw_txt, strict_zero_registry=zero_reg)
            _, prose_mentions = parser.parse_document(text=txt, doc_id=did, page_num=1)
            stage_map = {
                "raw_llm": cands,
                "llm_rdkit": eng_full._run_rdkit_gate(txt, did, copy.deepcopy(cands)).accepted_records,
                "llm_pure_auditor": eng_full._run_full_dual_audit(
                    txt, did, copy.deepcopy(cands), prose_mentions
                ).accepted_records,
            }
            gold_list = doc["gold_records"]
            for sk, acc in stage_map.items():
                mg: Set[int] = set()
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
                per_counts[sk].append((tp_d, fp_d, fn_d))
                per_gold_sets[sk].append(mg)
        return per_counts, per_gold_sets

    n_d = len(docs_list)
    rng_b = np.random.default_rng(seed)
    # Shared excerpt-cluster resample indices across all 6 pre-specified contrasts
    idx_b = rng_b.integers(0, n_d, size=(n_boot, n_d))

    paired_contrasts: List[Dict[str, Any]] = []
    raw_wil_ps: List[float] = []
    raw_sign_ps: List[float] = []

    for m_name in models:
        pdc, pdg = _per_doc_eval(m_name)
        for s_hi, s_lo in (("llm_pure_auditor", "raw_llm"), ("llm_pure_auditor", "llm_rdkit")):
            arr_hi = np.asarray(pdc[s_hi], dtype=float)
            arr_lo = np.asarray(pdc[s_lo], dtype=float)

            # Exact sample observed micro-F1 point estimate
            tot_hi = arr_hi.sum(axis=0)
            tot_lo = arr_lo.sum(axis=0)
            f1_hi_obs = 2.0 * tot_hi[0] / max(1.0, 2.0 * tot_hi[0] + tot_hi[1] + tot_hi[2])
            f1_lo_obs = 2.0 * tot_lo[0] / max(1.0, 2.0 * tot_lo[0] + tot_lo[1] + tot_lo[2])
            delta_obs_pp = (f1_hi_obs - f1_lo_obs) * 100.0

            # Shared paired cluster bootstrap distribution
            sum_hi = arr_hi[idx_b].sum(axis=1)
            sum_lo = arr_lo[idx_b].sum(axis=1)
            f1_hi_b = 2.0 * sum_hi[:, 0] / np.maximum(1.0, 2.0 * sum_hi[:, 0] + sum_hi[:, 1] + sum_hi[:, 2])
            f1_lo_b = 2.0 * sum_lo[:, 0] / np.maximum(1.0, 2.0 * sum_lo[:, 0] + sum_lo[:, 1] + sum_lo[:, 2])
            diff_pp = (f1_hi_b - f1_lo_b) * 100.0

            # Excerpt-level error count reduction (FP + FN) for paired Wilcoxon & exact sign tests
            err_lo = arr_lo[:, 1] + arr_lo[:, 2]
            err_hi = arr_hi[:, 1] + arr_hi[:, 2]
            diff_err = err_lo - err_hi
            nz = diff_err != 0
            n_nz = int(np.sum(nz))
            n_improved = int(np.sum(diff_err > 0))
            p_wil = float(wilcoxon(err_lo[nz], err_hi[nz]).pvalue) if n_nz > 0 else 1.0
            p_sign = float(binomtest(n_improved, n_nz, 0.5, alternative="two-sided").pvalue) if n_nz > 0 else 1.0

            # Exact per-gold-index target loss count across all excerpts
            valid_targets_lost = int(
                sum(len(lo_set - hi_set) for lo_set, hi_set in zip(pdg[s_lo], pdg[s_hi]))
            )

            raw_wil_ps.append(p_wil)
            raw_sign_ps.append(p_sign)
            paired_contrasts.append(
                {
                    "model": m_name,
                    "contrast": f"{s_hi}_vs_{s_lo}",
                    "delta_f1_pp_observed": round(float(delta_obs_pp), 2),
                    "delta_f1_pp_bootstrap_mean": round(float(diff_pp.mean()), 2),
                    "delta_f1_pp_95ci": [
                        round(float(np.percentile(diff_pp, 2.5)), 2),
                        round(float(np.percentile(diff_pp, 97.5)), 2),
                    ],
                    "mean_error_delta_per_doc": round(float((err_hi - err_lo).mean()), 3),
                    "n_nonzero_excerpts": n_nz,
                    "n_improved_excerpts": n_improved,
                    "valid_targets_lost": valid_targets_lost,
                    "wilcoxon_p_raw": p_wil,
                    "sign_test_p_raw": p_sign,
                }
            )

    # Full float64 Holm-Bonferroni step-down adjustment (NO pre-rounding!)
    wil_holm = holm_adjust(raw_wil_ps)
    sign_holm = holm_adjust(raw_sign_ps)
    for rec, wh, sh in zip(paired_contrasts, wil_holm, sign_holm):
        rec["wilcoxon_p_holm"] = wh
        rec["sign_test_p_holm"] = sh

    return paired_contrasts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cached-only",
        action="store_true",
        help="Score only excerpts with saved v2 JSON calls; never contact a provider.",
    )
    args = ap.parse_args()
    api_key = (
        ""
        if args.cached_only
        else (os.environ.get("CHEMLIT_API_KEY") or os.environ.get("CHEMLIT_LLM_API_KEY") or "")
    )
    base_url = (
        os.environ.get("CHEMLIT_BASE_URL")
        or os.environ.get("CHEMLIT_LLM_BASE_URL")
        or "https://api.anthropic.com"
    )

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

    paired_contrasts_48 = compute_paired_stage_contrasts(
        models, paired_48, traces_by_model, zero_reg=False, seed=2026
    )
    paired_contrasts_48_zero_reg = compute_paired_stage_contrasts(
        models, paired_48, traces_by_model, zero_reg=True, seed=2026
    )
    paired_contrasts_16 = compute_paired_stage_contrasts(
        models, paired_16, traces_by_model, zero_reg=True, seed=2026
    )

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
        "paired_stage_contrasts_48": paired_contrasts_48,
        "paired_stage_contrasts_48_strict_zero_registry": paired_contrasts_48_zero_reg,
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
            "paired_stage_contrasts_16": paired_contrasts_16,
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
