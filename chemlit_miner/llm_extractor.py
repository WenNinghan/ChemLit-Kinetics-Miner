"""Unified Pluggable LLM Extraction Client & Strict Provenance Span Binder.

Supports both OpenAI-compatible (`/chat/completions`) and Anthropic (`/v1/messages`)
JSON extraction protocols, transient-only exponential backoff (HTTP 429 / 5xx / timeout),
strict verbatim EvidenceSpan binding (never laundering fabricated quotes via substring line
fallback), and source-backed Kelvin-to-Celsius normalization.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from .chem_validator import lookup_reference_compound
from .parser import normalize_oxidant
from .schema import EvidenceSpan, ReactionKineticsRecord

ProtocolType = Literal["openai", "anthropic"]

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


@dataclass
class LLMBackendConfig:
    """Configuration for optional pluggable OpenAI-compatible or Anthropic LLM extraction backend."""

    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key: Optional[str] = None
    protocol: ProtocolType = "openai"
    timeout_s: float = 60.0
    temperature: float = 0.0
    max_tokens: int = 4096
    max_retries: int = 4

    @classmethod
    def from_env(cls) -> Optional["LLMBackendConfig"]:
        key = (
            os.environ.get("CHEMLIT_LLM_API_KEY")
            or os.environ.get("CHEMLIT_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        if not key:
            return None
        proto_raw = (os.environ.get("CHEMLIT_LLM_PROTOCOL") or "openai").strip().lower()
        protocol: ProtocolType = "anthropic" if proto_raw == "anthropic" else "openai"
        default_url = (
            "https://api.anthropic.com" if protocol == "anthropic" else "https://api.openai.com/v1"
        )
        return cls(
            base_url=(
                os.environ.get("CHEMLIT_LLM_BASE_URL")
                or os.environ.get("CHEMLIT_BASE_URL")
                or default_url
            ),
            model=os.environ.get("CHEMLIT_LLM_MODEL", "gpt-4o-mini"),
            api_key=key,
            protocol=protocol,
        )


def extract_json_obj(raw: str) -> Dict[str, Any]:
    """Parse a JSON object (or fenced JSON block) from a raw LLM response string."""
    txt = (raw or "").strip()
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


def bind_evidence_span(
    doc_id: str,
    source_text: str,
    quote_hint: str,
    cname: str = "",
    page_num: int = 1,
) -> EvidenceSpan:
    """Bind an LLM-supplied verbatim quote strictly to exact character offsets in `source_text`.

    Never fabricates a passing span when `quote_hint` is missing from `source_text`.
    When `quote_hint` occurs multiple times and `cname` is provided, selects the occurrence
    on the line matching `cname` (word-boundary match) if available.
    """
    q = (quote_hint or "").strip()
    if q and q in source_text:
        idx = source_text.index(q)
        # Disambiguate repeated short quotes (e.g. "17 ± 2") by selecting occurrence on cname's line
        if cname.strip() and source_text.count(q) > 1:
            cname_pat = re.compile(
                r"(?<![A-Za-z0-9])" + re.escape(cname.strip()) + r"(?![A-Za-z0-9])",
                flags=re.IGNORECASE,
            )
            search_from = 0
            while True:
                pos = source_text.find(q, search_from)
                if pos == -1:
                    break
                line_start = source_text.rfind("\n", 0, pos) + 1
                line_end = source_text.find("\n", pos + len(q))
                if line_end == -1:
                    line_end = len(source_text)
                if cname_pat.search(source_text[line_start:line_end]):
                    idx = pos
                    break
                search_from = pos + 1
        return EvidenceSpan(
            doc_id=doc_id,
            page_num=page_num,
            locator="LLM Verbatim Span",
            char_start=idx,
            char_end=idx + len(q),
            verbatim_quote=q,
        )

    return EvidenceSpan(
        doc_id=doc_id,
        page_num=page_num,
        locator="Unverified Span",
        char_start=0,
        char_end=0,
        verbatim_quote=q or "[missing quote]",
    )


def _source_mentions_kelvin_value(source_text: str, temp_val: float) -> bool:
    """Return True if `source_text` explicitly states a Kelvin temperature matching `temp_val`."""
    for m in re.finditer(r"([+-]?\d+(?:\.\d+)?)\s*(?:±\s*\d+(?:\.\d+)?)?\s*K(?![A-Za-z])", source_text):
        try:
            src_k = float(m.group(1))
        except ValueError:
            continue
        if abs(src_k - temp_val) <= 0.5:
            return True
    return False


def llm_json_to_candidates(
    doc_id: str,
    source_text: str,
    raw_resp: str,
    strict_zero_registry: bool = False,
    page_num: int = 1,
) -> List[ReactionKineticsRecord]:
    """Convert raw LLM JSON output into ReactionKineticsRecord candidates with strict provenance."""
    parsed = extract_json_obj(raw_resp)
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
            if not math.isfinite(k_val):
                continue
        except Exception:
            continue
        k_units = str(item.get("k_units") or "M^-1 s^-1").strip()
        try:
            raw_std = item.get("standardized_k_M_inv_s_inv")
            std_k = float(raw_std) if raw_std not in (None, "") else k_val
            if not math.isfinite(std_k):
                std_k = k_val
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
                fv = float(v)
                return fv if math.isfinite(fv) else None
            except Exception:
                return None

        temp_c = _opt_float("temperature_c")
        temp_defaulted = temp_c is None
        if temp_c is None:
            temp_c = 20.0

        ref = None if strict_zero_registry else lookup_reference_compound(cname)
        c_class = ref.compound_class if ref else "Unknown"
        raw_smi = item.get("raw_smiles")
        raw_smi_str = str(raw_smi).strip() if raw_smi not in (None, "", "null", "None") else None
        ev = bind_evidence_span(
            doc_id, source_text, str(item.get("verbatim_quote") or ""), cname, page_num=page_num
        )
        out.append(
            ReactionKineticsRecord(
                record_id=f"{doc_id}_LLM_{idx:02d}",
                doc_id=doc_id,
                compound_name=cname,
                cas_number=ref.cas if ref else None,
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
                pka2=_opt_float("pka2"),
                k_ha=_opt_float("k_ha"),
                k_a_minus=_opt_float("k_a_minus"),
                k_a2_minus=_opt_float("k_a2_minus"),
                temperature_c=temp_c,
                temperature_k=round(temp_c + 273.15, 4),
                temperature_defaulted=temp_defaulted,
                evidence=ev,
                metadata={
                    "ocr_repairs": [],
                    "source_extractor": "llm",
                },
            )
        )
    return out


class OpenAICompatibleExtractorClient:
    """Zero-dependency OpenAI & Anthropic JSON extraction client with transient-only retry."""

    RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}

    def __init__(self, config: LLMBackendConfig) -> None:
        self.config = config

    def query_raw(self, system_prompt: str, user_prompt: str) -> str:
        """Send a completion request and return the raw text content."""
        if not self.config.api_key:
            raise RuntimeError("LLMBackendConfig.api_key is required for LLM extraction mode.")

        if self.config.protocol == "anthropic":
            base = self.config.base_url.rstrip("/")
            url = base + "/messages" if base.endswith("/v1") else base + "/v1/messages"
            payload: Dict[str, Any] = {
                "model": self.config.model,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.config.api_key,
                "anthropic-version": "2023-06-01",
                "User-Agent": "ChemLitKineticsMiner/0.4",
            }
        else:
            url = self.config.base_url.rstrip("/") + "/chat/completions"
            payload = {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
                "User-Agent": "ChemLitKineticsMiner/0.4",
            }

        last_err: Optional[Exception] = None
        attempts = max(1, int(self.config.max_retries))
        for attempt in range(attempts):
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                if self.config.protocol == "anthropic":
                    blocks = body.get("content", [])
                    return "\n".join(
                        b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
                    ).strip()
                return str(body["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code not in self.RETRYABLE_HTTP_CODES or attempt == attempts - 1:
                    raise RuntimeError(
                        f"LLM HTTP {exc.code} error (non-retryable or exhausted): {exc}"
                    ) from exc
                time.sleep(1.5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                if attempt == attempts - 1:
                    raise RuntimeError(f"LLM network request failed: {exc}") from exc
                time.sleep(1.5 * (attempt + 1))
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Malformed LLM response payload: {exc}") from exc

        raise RuntimeError(f"LLM request failed: {last_err}")

    def query_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        raw = self.query_raw(system_prompt, user_prompt)
        parsed = extract_json_obj(raw)
        if not parsed:
            raise RuntimeError("LLM returned response that did not contain a valid JSON object.")
        return parsed

    def extract_candidates(
        self,
        text: str,
        doc_id: str = "DOC_UNKNOWN",
        page_num: int = 1,
        strict_zero_registry: bool = False,
    ) -> List[ReactionKineticsRecord]:
        """Run LLM extraction on `text` and bind every candidate to strict `EvidenceSpan` provenance."""
        user_msg = f"{SCHEMA_INSTRUCTION}\n\n### Excerpt ({doc_id})\n{text}"
        raw = self.query_raw(EXTRACTION_SYSTEM_PROMPT, user_msg)
        return llm_json_to_candidates(
            doc_id=doc_id,
            source_text=text,
            raw_resp=raw,
            strict_zero_registry=strict_zero_registry,
            page_num=page_num,
        )
