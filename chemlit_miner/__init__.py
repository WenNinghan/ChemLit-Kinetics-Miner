"""ChemLit-Kinetics-Miner: Evidence-Traceable Scientific Literature Extraction & Cheminformatics Verification."""

from .chem_validator import (
    REFERENCE_COMPOUNDS,
    SMOLUCHOWSKI_AQUEOUS_LIMIT,
    ChemValidator,
    infer_ionizable_profile,
    lookup_reference_compound,
    normalize_rate_units,
    validate_chemical_structure,
    verify_speciation_physics,
)
from .cross_verifier import (
    CrossVerificationEngine,
    ExtractionRunOutput,
    ExtractorMode,
    LLMBackendConfig,
    OpenAICompatibleExtractorClient,
)
from .llm_extractor import bind_evidence_span, extract_json_obj, llm_json_to_candidates
from .mcp_server import TOOL_DEFINITIONS, ChemLitMCPServer, run_mcp_stdio_server
from .parser import (
    ParsedRateValue,
    ProseMention,
    ScientificKineticsParser,
    parse_ph_and_matrix,
    parse_scientific_rate_string,
    parse_temperature,
)
from .schema import (
    AuditStatus,
    ChemAuditReport,
    ChemicalValidationResult,
    CrossCheckAuditLog,
    EvidenceSpan,
    ReactionKineticsRecord,
    SpeciationCheckResult,
)

__version__ = "0.1.0"

__all__ = [
    "AuditStatus",
    "ChemAuditReport",
    "ChemLitMCPServer",
    "ChemValidator",
    "ChemicalValidationResult",
    "CrossCheckAuditLog",
    "CrossVerificationEngine",
    "EvidenceSpan",
    "ExtractionRunOutput",
    "ExtractorMode",
    "LLMBackendConfig",
    "OpenAICompatibleExtractorClient",
    "ParsedRateValue",
    "ProseMention",
    "REFERENCE_COMPOUNDS",
    "ReactionKineticsRecord",
    "SMOLUCHOWSKI_AQUEOUS_LIMIT",
    "ScientificKineticsParser",
    "SpeciationCheckResult",
    "TOOL_DEFINITIONS",
    "bind_evidence_span",
    "extract_json_obj",
    "infer_ionizable_profile",
    "llm_json_to_candidates",
    "lookup_reference_compound",
    "normalize_rate_units",
    "parse_ph_and_matrix",
    "parse_scientific_rate_string",
    "parse_temperature",
    "run_mcp_stdio_server",
    "validate_chemical_structure",
    "verify_speciation_physics",
]
