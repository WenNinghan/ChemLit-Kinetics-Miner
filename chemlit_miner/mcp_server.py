"""Model Context Protocol (MCP) JSON-RPC 2.0 Stdio Server & Tool Registry.

Exposes deterministic cheminformatics & domain-physics verification tools for
Claude Code, Codex, OmniHarness, and AI4Science literature agents:
  1. `extract_kinetics_records`: Dual-agent literature extraction + RDKit/physics audit.
  2. `validate_smiles_and_units`: Canonical RDKit structure + unit/log10(k)/diffusion audit.
  3. `verify_speciation_kinetics`: Henderson-Hasselbalch speciation physics verification.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Tuple

from .chem_validator import ChemValidator, verify_speciation_physics
from .cross_verifier import CrossVerificationEngine, PipelineMode

SERVER_NAME = "chemlit-kinetics-miner"
SERVER_VERSION = "0.1.0"
DEFAULT_MCP_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_MCP_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
MAX_MCP_MESSAGE_BYTES = 4 * 1024 * 1024  # 4 MiB framing cap
MAX_TEXT_CHARS = 500_000
MAX_SMILES_CHARS = 2_000


TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "extract_kinetics_records",
        "description": (
            "Extract aqueous oxidation rate constants (O3, •OH, SO4•-, ClO•), experimental "
            "conditions (pH, T, pKa, water matrix), canonical RDKit SMILES/InChIKey, and exact "
            "character-offset EvidenceSpan provenance from Markdown/LaTeX/OCR paper excerpts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "maxLength": MAX_TEXT_CHARS,
                    "description": "Scientific Markdown, LaTeX tabular, or OCR prose excerpt.",
                },
                "doc_id": {
                    "type": "string",
                    "default": "MCP_DOC_01",
                    "description": "Source document identifier or DOI.",
                },
                "page_num": {
                    "type": "integer",
                    "default": 1,
                    "minimum": 1,
                    "description": "1-based page number.",
                },
                "pipeline_mode": {
                    "type": "string",
                    "enum": ["baseline", "rdkit_gate", "full"],
                    "default": "full",
                    "description": "Verification depth ('full' runs Dual-Agent + RDKit + Physics Audit).",
                },
                "strict_zero_registry": {
                    "type": "boolean",
                    "default": False,
                    "description": "Disable internal reference compound registry lookup/injection.",
                },
            },
            "required": ["text"],
        },
    },
    {
        "name": "validate_smiles_and_units",
        "description": (
            "Validate a compound name / raw SMILES via RDKit (catching valence & broken-ring "
            "hallucinations, computing canonical SMILES, InChIKey, formula, exact MW, charge) "
            "and audit rate constant units, log10(k) parity, Smoluchowski diffusion bounds, and speciation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "compound_name": {
                    "type": "string",
                    "description": "Compound common name or CAS number.",
                },
                "raw_smiles": {
                    "type": ["string", "null"],
                    "default": None,
                    "maxLength": MAX_SMILES_CHARS,
                    "description": "Raw SMILES string to sanitize and canonicalize.",
                },
                "k_value": {
                    "type": "number",
                    "description": "Numeric rate constant value in reported units.",
                },
                "k_units": {
                    "type": "string",
                    "default": "M^-1 s^-1",
                    "description": "Reported rate constant units (e.g. 'M^-1 s^-1', 'mM^-1 s^-1', 'M^-1 min^-1').",
                },
                "reported_log10_k": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Reported log10(k) for logarithmic cross-checking.",
                },
                "ph": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Experimental pH.",
                },
                "pka": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Compound acid dissociation constant pKa.",
                },
                "pka2": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Optional second acid dissociation constant pKa2.",
                },
                "k_ha": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Optional intrinsic protonated species rate constant k_HA (M^-1 s^-1).",
                },
                "k_a_minus": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Optional intrinsic conjugate-base rate constant k_A- (M^-1 s^-1).",
                },
                "k_a2_minus": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Optional intrinsic di-deprotonated species rate constant k_A2- (M^-1 s^-1).",
                },
                "temperature_c": {
                    "type": "number",
                    "default": 20.0,
                    "description": "Experimental temperature in degrees Celsius (°C).",
                },
                "strict_zero_registry": {
                    "type": "boolean",
                    "default": False,
                    "description": "Disable internal reference compound registry lookup.",
                },
            },
            "required": ["compound_name", "k_value"],
        },
    },
    {
        "name": "verify_speciation_kinetics",
        "description": (
            "Verify acid-base speciation kinetics consistency using the Henderson-Hasselbalch "
            "law k_app(pH) = alpha_0*k_HA + alpha_1*k_A- (and diprotic extension), catching "
            "pH <-> pKa column swaps and unphysical apparent rate constants."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ph": {"type": "number", "description": "Experimental aqueous pH."},
                "pka": {"type": "number", "description": "Acid dissociation constant pKa."},
                "k_ha": {
                    "type": "number",
                    "description": "Intrinsic protonated/acid species rate constant k_HA (M^-1 s^-1).",
                },
                "k_a_minus": {
                    "type": "number",
                    "description": "Intrinsic deprotonated/base species rate constant k_A- (M^-1 s^-1).",
                },
                "reported_k_app": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Reported apparent second-order rate constant k_app(pH) in M^-1 s^-1.",
                },
                "pka2": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Optional second dissociation constant pKa2 for diprotic compounds.",
                },
                "k_a2_minus": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Optional intrinsic rate constant of doubly deprotonated species (M^-1 s^-1).",
                },
                "tolerance_log": {
                    "type": "number",
                    "default": 0.15,
                    "description": "Maximum allowed |log10(reported_k_app) - log10(predicted_k_app)|.",
                },
            },
            "required": ["ph", "pka", "k_ha", "k_a_minus"],
        },
    },
]


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a finite number.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Parameter '{name}' must be finite (got {val}).")
    return fval


def _optional_finite_float(val: Any, name: str) -> Optional[float]:
    if val is None:
        return None
    return _require_finite_float(val, name)


class ChemLitMCPServer:
    """Standard Model Context Protocol (MCP) JSON-RPC 2.0 server with exact UTF-8 byte framing."""

    def __init__(self) -> None:
        self.validator = ChemValidator()
        self._tool_handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            "extract_kinetics_records": self._tool_extract_kinetics_records,
            "validate_smiles_and_units": self._tool_validate_smiles_and_units,
            "verify_speciation_kinetics": self._tool_verify_speciation_kinetics,
        }

    def _tool_extract_kinetics_records(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if "text" not in args or not isinstance(args["text"], str):
            raise ValueError("Parameter 'text' (string) is required.")
        text = args["text"]
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"Parameter 'text' exceeds maximum length of {MAX_TEXT_CHARS} characters.")
        mode: PipelineMode = args.get("pipeline_mode", "full")
        if mode not in ("baseline", "rdkit_gate", "full"):
            raise ValueError(f"Invalid pipeline_mode '{mode}'.")
        doc_id_raw = args.get("doc_id", "MCP_DOC_01")
        if not isinstance(doc_id_raw, str) or not doc_id_raw.strip():
            raise ValueError("Parameter 'doc_id' must be a non-empty string.")
        page_num_raw = args.get("page_num", 1)
        if isinstance(page_num_raw, bool) or not isinstance(page_num_raw, int) or page_num_raw < 1:
            raise ValueError("Parameter 'page_num' must be an integer >= 1.")
        strict_zero = args.get("strict_zero_registry", False)
        if not isinstance(strict_zero, bool):
            raise ValueError("Parameter 'strict_zero_registry' must be a boolean.")

        validator = ChemValidator(strict_zero_registry=strict_zero) if strict_zero else self.validator
        engine = CrossVerificationEngine(
            mode=mode, validator=validator, strict_zero_registry=strict_zero
        )
        out = engine.run(text=text, doc_id=doc_id_raw, page_num=page_num_raw)
        return {
            "doc_id": out.doc_id,
            "pipeline_mode": out.pipeline_mode,
            "num_accepted": len(out.accepted_records),
            "num_rejected": len(out.rejected_records),
            "accepted_records": [r.model_dump() for r in out.accepted_records],
            "rejected_records": [r.model_dump() for r in out.rejected_records],
            "audit_reports": [rep.model_dump() for rep in out.audit_reports],
        }

    def _tool_validate_smiles_and_units(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if "compound_name" not in args or "k_value" not in args:
            raise ValueError("Parameters 'compound_name' and 'k_value' are required.")
        if not isinstance(args["compound_name"], str) or not args["compound_name"].strip():
            raise ValueError("Parameter 'compound_name' must be a non-empty string.")
        raw_smiles = args.get("raw_smiles")
        if raw_smiles is not None:
            if not isinstance(raw_smiles, str):
                raise ValueError("Parameter 'raw_smiles' must be a string or null.")
            if len(raw_smiles) > MAX_SMILES_CHARS:
                raise ValueError(f"Parameter 'raw_smiles' exceeds maximum length of {MAX_SMILES_CHARS}.")
        k_units = args.get("k_units", "M^-1 s^-1")
        if not isinstance(k_units, str):
            raise ValueError("Parameter 'k_units' must be a string.")
        strict_zero = args.get("strict_zero_registry", False)
        if not isinstance(strict_zero, bool):
            raise ValueError("Parameter 'strict_zero_registry' must be a boolean.")

        validator = ChemValidator(strict_zero_registry=strict_zero) if strict_zero else self.validator
        res = validator.validate(
            compound_name=args["compound_name"],
            k_value=_require_finite_float(args["k_value"], "k_value"),
            k_units=k_units,
            raw_smiles=raw_smiles,
            reported_log10_k=_optional_finite_float(args.get("reported_log10_k"), "reported_log10_k"),
            ph=_optional_finite_float(args.get("ph"), "ph"),
            pka=_optional_finite_float(args.get("pka"), "pka"),
            pka2=_optional_finite_float(args.get("pka2"), "pka2"),
            k_ha=_optional_finite_float(args.get("k_ha"), "k_ha"),
            k_a_minus=_optional_finite_float(args.get("k_a_minus"), "k_a_minus"),
            k_a2_minus=_optional_finite_float(args.get("k_a2_minus"), "k_a2_minus"),
            temperature_c=_require_finite_float(args.get("temperature_c", 20.0), "temperature_c"),
        )
        return res.model_dump()

    def _tool_verify_speciation_kinetics(self, args: Dict[str, Any]) -> Dict[str, Any]:
        for req_key in ("ph", "pka", "k_ha", "k_a_minus"):
            if req_key not in args:
                raise ValueError(f"Parameter '{req_key}' is required.")
        spec_res = verify_speciation_physics(
            ph=_require_finite_float(args["ph"], "ph"),
            pka=_require_finite_float(args["pka"], "pka"),
            k_ha=_require_finite_float(args["k_ha"], "k_ha"),
            k_a_minus=_require_finite_float(args["k_a_minus"], "k_a_minus"),
            reported_k_app=_optional_finite_float(args.get("reported_k_app"), "reported_k_app"),
            pka2=_optional_finite_float(args.get("pka2"), "pka2"),
            k_a2_minus=_optional_finite_float(args.get("k_a2_minus"), "k_a2_minus"),
            tolerance_log=_require_finite_float(args.get("tolerance_log", 0.15), "tolerance_log"),
        )
        return spec_res.model_dump()

    def handle_request(self, request: Any) -> Optional[Dict[str, Any]]:
        """Process a single JSON-RPC 2.0 message and return response dict (or None for notifications)."""
        if not isinstance(request, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32600,
                    "message": "Invalid Request: JSON-RPC message must be a JSON object.",
                },
            }

        has_id = "id" in request
        req_id = request.get("id")
        if has_id and req_id is not None and not isinstance(req_id, (str, int)):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: 'id' must be a string, integer, or null."},
            }

        if request.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": req_id if has_id else None,
                "error": {"code": -32600, "message": "Invalid Request: 'jsonrpc' must be '2.0'."},
            }

        method = request.get("method")
        if not isinstance(method, str) or not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id if has_id else None,
                "error": {"code": -32600, "message": "Invalid Request: 'method' must be a non-empty string."},
            }

        # Notifications do not have an "id" and expect no response
        if not has_id:
            return None

        raw_params = request.get("params")
        if raw_params is None:
            params: Dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'params' must be a JSON object."},
            }

        if method == "initialize":
            client_version = params.get("protocolVersion")
            negotiated_version = (
                client_version
                if isinstance(client_version, str) and client_version in SUPPORTED_MCP_PROTOCOL_VERSIONS
                else DEFAULT_MCP_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated_version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOL_DEFINITIONS},
            }

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: 'name' must be a non-empty string."},
                }
            raw_args = params.get("arguments")
            if raw_args is None:
                arguments: Dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                arguments = raw_args
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: 'arguments' must be a JSON object."},
                }
            if tool_name not in self._tool_handlers:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": f"Unknown MCP tool '{tool_name}'. Available: {list(self._tool_handlers)}",
                    },
                }
            try:
                payload = self._tool_handlers[tool_name](arguments)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(payload, ensure_ascii=False, indent=2),
                            }
                        ],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }
            except Exception as exc:  # noqa: BLE001
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Tool execution error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    @staticmethod
    def _read_exact_bytes(reader: BinaryIO, length: int) -> bytes:
        chunks: List[bytes] = []
        remaining = length
        while remaining > 0:
            chunk = reader.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _read_framed_message(
        self, reader: BinaryIO
    ) -> Optional[Tuple[Optional[bytes], bool, Optional[str]]]:
        """Read next message from binary stream.

        Returns None on clean EOF, or `(body_bytes, use_content_length, parse_error_message)`.
        """
        while True:
            line = reader.readline()
            if not line:
                return None
            stripped = line.strip()
            if not stripped:
                continue

            # NDJSON line starts directly with JSON payload token
            if stripped.startswith((b"{", b"[")) or b":" not in stripped:
                return (stripped, False, None)

            # Parse HTTP/LSP-style header block (supports Content-Length in any header position)
            headers: Dict[bytes, bytes] = {}
            k_b, v_b = stripped.split(b":", 1)
            headers[k_b.strip().lower()] = v_b.strip()
            while True:
                hdr = reader.readline()
                if not hdr or hdr.strip() == b"":
                    break
                if b":" in hdr:
                    hk, hv = hdr.strip().split(b":", 1)
                    headers[hk.strip().lower()] = hv.strip()

            if b"content-length" not in headers:
                return (None, True, "Parse error: missing Content-Length header.")

            cl_raw = headers[b"content-length"].decode("ascii", errors="replace").strip()
            try:
                length = int(cl_raw)
                if length < 0 or length > MAX_MCP_MESSAGE_BYTES:
                    raise ValueError(f"length {length} outside [0, {MAX_MCP_MESSAGE_BYTES}]")
            except ValueError as exc:
                return (None, True, f"Parse error: invalid Content-Length ({exc}).")

            body = self._read_exact_bytes(reader, length)
            if len(body) < length:
                return (
                    None,
                    True,
                    f"Parse error: truncated framed body (expected {length} bytes, got {len(body)}).",
                )
            return (body, True, None)

    def serve_stdio(
        self,
        in_stream: Optional[BinaryIO] = None,
        out_stream: Optional[BinaryIO] = None,
    ) -> None:
        """Run JSON-RPC 2.0 server over binary stdio (exact UTF-8 Content-Length & NDJSON)."""
        reader: BinaryIO = in_stream if in_stream is not None else sys.stdin.buffer
        writer: BinaryIO = out_stream if out_stream is not None else sys.stdout.buffer

        while True:
            try:
                frame = self._read_framed_message(reader)
            except Exception as exc:  # noqa: BLE001
                self._write_response(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Stream read error: {exc}"},
                    },
                    use_content_length=False,
                    writer=writer,
                )
                break

            if frame is None:
                break

            raw_bytes, use_content_length, frame_err = frame
            if frame_err is not None or raw_bytes is None:
                self._write_response(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": frame_err or "Parse error"},
                    },
                    use_content_length=use_content_length,
                    writer=writer,
                )
                continue

            try:
                raw_text = raw_bytes.decode("utf-8")
                req = json.loads(raw_text)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._write_response(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    },
                    use_content_length=use_content_length,
                    writer=writer,
                )
                continue

            try:
                resp = self.handle_request(req)
            except Exception as exc:  # noqa: BLE001
                resp = {
                    "jsonrpc": "2.0",
                    "id": req.get("id") if isinstance(req, dict) else None,
                    "error": {"code": -32603, "message": f"Internal error: {exc}"},
                }

            if resp is not None:
                self._write_response(resp, use_content_length=use_content_length, writer=writer)

    @staticmethod
    def _write_response(
        resp: Dict[str, Any],
        use_content_length: bool = False,
        writer: Optional[BinaryIO] = None,
    ) -> None:
        out: BinaryIO = writer if writer is not None else sys.stdout.buffer
        body_bytes = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        if use_content_length:
            header_bytes = f"Content-Length: {len(body_bytes)}\r\n\r\n".encode("ascii")
            out.write(header_bytes + body_bytes)
        else:
            out.write(body_bytes + b"\n")
        out.flush()


def run_mcp_stdio_server() -> None:
    """Entrypoint for `chemlit-mcp` console script."""
    server = ChemLitMCPServer()
    server.serve_stdio()


if __name__ == "__main__":
    run_mcp_stdio_server()
