"""Build an Out-of-Lexicon Published-Kinetics Holdout Benchmark (`strict_zero_registry=True`).

Compiles 16 multi-format excerpts (Markdown pipe tables, LaTeX tabulars with unit footnotes,
and experimental kinetic prose) covering 34 published aqueous oxidation rate constants across
34 distinct organic compounds that have ZERO overlap with `REFERENCE_COMPOUNDS` (verified by
both identifier lookup and 14-character InChIKey connectivity layer), plus 6 structural/physical
extraction traps (OCSR valence/ring errors, pseudo-first-order rate units, millimolar unit confusion,
log10(k) mismatch, and super-diffusion exponent misread).

Experimental rate constants, pH, temperature, canonical SMILES, and DOIs are drawn from
published aqueous ozonation and radical kinetics studies:
  - Hoigne & Bader, Water Res. 1983, 17(2), 173-183 & 185-194 (10.1016/0043-1354(83)90098-2)
  - Zimmermann et al., Water Res. 2011, 45(2), 605-617 (10.1016/j.watres.2011.01.022)
  - Lee & von Gunten, Water Res. 2012, 46(19), 6177-6195 (10.1016/j.watres.2012.06.006)
  - Buxton et al., J. Phys. Chem. Ref. Data 1988, 17(2), 513-886 (10.1063/1.555805)
  - Neta, Huie & Ross, J. Phys. Chem. Ref. Data 1988, 17(3), 1027-1284 (10.1063/1.555808)
  - Borowska et al., Chemosphere 2014 (10.1016/j.chemosphere.2014.05.068)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemlit_miner.chem_validator import REFERENCE_COMPOUNDS, lookup_reference_compound


def _canon(smiles: str) -> tuple[str, str]:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"Invalid SMILES in holdout builder: {smiles}"
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), Chem.MolToInchiKey(mol)


def _gold(
    name: str,
    cclass: str,
    smiles: str,
    oxidant: str,
    std_k: float,
    ph: float,
    temp_c: float = 20.0,
    inequality: str | None = None,
    pka: float | None = None,
    cat: str = "CLEAN_GOLD",
) -> Dict[str, Any]:
    csmi, ik = _canon(smiles)
    return {
        "compound_name": name,
        "compound_class": cclass,
        "inchikey": ik,
        "canonical_smiles": csmi,
        "oxidant": oxidant,
        "standardized_k": std_k,
        "inequality": inequality,
        "ph": ph,
        "pka": pka,
        "temperature_c": temp_c,
        "failure_category": cat,
    }


def build_holdout_documents() -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = [
        {
            "doc_id": "PUB_001",
            "source_citation": "Zimmermann et al., Water Res. 2011, 45, 605-617 (DOI: 10.1016/j.watres.2011.01.022)",
            "format_type": "markdown_table",
            "primary_family": "Heterocycles",
            "text": (
                "Second-order ozone rate constants of corrosion inhibitors measured at T = 20.0 °C in buffered water:\n\n"
                "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| 1H-Benzotriazole | c1ccc2[nH]nnc2c1 | O3 | 35.9 | 1.56 | 2.0 | 20.0 |\n"
                "| 5-Methyl-1H-benzotriazole | Cc1ccc2[nH]nnc2c1 | O3 | 178 | 2.25 | 2.0 | 20.0 |\n"
            ),
            "gold_records": [
                _gold("1H-Benzotriazole", "Amines", "c1ccc2[nH]nnc2c1", "O3", 35.9, 2.0, 20.0),
                _gold("5-Methyl-1H-benzotriazole", "Amines", "Cc1ccc2[nH]nnc2c1", "O3", 178.0, 2.0, 20.0),
            ],
            "injected_traps": [],
        },
        {
            "doc_id": "PUB_002",
            "source_citation": "Lee & von Gunten, Water Res. 2012, 46, 6177-6195 (DOI: 10.1016/j.watres.2012.06.006)",
            "format_type": "markdown_table",
            "primary_family": "Olefins",
            "text": (
                "Apparent second-order ozonation kinetics for unsaturated carbonyls and acrylamides at pH = 7.0, T = 20.0 °C:\n\n"
                "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| 1-Penten-3-one | C=CC(=O)CC | O3 | 5.90 × 10^4 | 4.77 | 7.0 | 20.0 |\n"
                "| 2-Acetamidoacrylic acid | C=C(NC(C)=O)C(=O)O | O3 | 9.40 × 10^5 | 5.97 | 7.0 | 20.0 |\n"
            ),
            "gold_records": [
                _gold("1-Penten-3-one", "Olefins", "C=CC(=O)CC", "O3", 5.90e4, 7.0, 20.0),
                _gold("2-Acetamidoacrylic acid", "Olefins", "C=C(NC(C)=O)C(=O)O", "O3", 9.40e5, 7.0, 20.0),
            ],
            "injected_traps": [],
        },
        {
            "doc_id": "PUB_003",
            "source_citation": "Hoigne & Bader, Water Res. 1983, 17, 173-183 (DOI: 10.1016/0043-1354(83)90098-2)",
            "format_type": "markdown_table",
            "primary_family": "Aromatics",
            "text": (
                "Direct molecular ozone reaction constants under acidic radical-scavenged conditions (T = 20.0 °C):\n\n"
                "| Compound | SMILES | Oxidant | k (L mol^-1 s^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| Benzaldehyde | O=Cc1ccccc1 | O3 | 2.50 | 0.40 | 1.7 | 20.0 |\n"
                "| Benzene | c1ccccc1 | O3 | 2.00 | 0.30 | 2.5 | 20.0 |\n"
                "| Anisole | COc1ccccc1 | O3 | 2.90 × 10^2 | 2.46 | 2.0 | 20.0 |\n"
            ),
            "gold_records": [
                _gold("Benzaldehyde", "Aromatics", "O=Cc1ccccc1", "O3", 2.50, 1.7, 20.0),
                _gold("Benzene", "Aromatics", "c1ccccc1", "O3", 2.00, 2.5, 20.0),
                _gold("Anisole", "Aromatics", "COc1ccccc1", "O3", 290.0, 2.0, 20.0),
            ],
            "injected_traps": [],
        },
        {
            "doc_id": "PUB_004",
            "source_citation": "Lee & von Gunten, Water Res. 2012, 46, 6177-6195 (DOI: 10.1016/j.watres.2012.06.006)",
            "format_type": "markdown_table_with_millimolar_unit",
            "primary_family": "Phenols",
            "text": (
                "Substituted phenols and hydroxybenzoates in phosphate-buffered water at pH = 7.0, T = 20.0 °C "
                "(rate constants reported in mM^-1 s^-1 alongside log10(k / M^-1 s^-1)):\n\n"
                "| Compound | SMILES | Oxidant | k (mM^-1 s^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| 2,4-Dimethylphenol | Cc1ccc(O)c(C)c1 | O3 | 83.6 | 4.92 | 7.0 | 20.0 |\n"
                "| 2,3-Dihydroxybenzoic acid | O=C(O)c1cccc(O)c1O | O3 | 2.09 × 10^3 | 6.32 | 7.0 | 20.0 |\n"
            ),
            "gold_records": [
                _gold("2,4-Dimethylphenol", "Phenols", "Cc1ccc(O)c(C)c1", "O3", 8.36e4, 7.0, 20.0, cat="UNIT_TRAP_REPAIRABLE"),
                _gold("2,3-Dihydroxybenzoic acid", "Phenols", "O=C(O)c1cccc(O)c1O", "O3", 2.09e6, 7.0, 20.0, cat="UNIT_TRAP_REPAIRABLE"),
            ],
            "injected_traps": [],
        },
        {
            "doc_id": "PUB_005",
            "source_citation": "Lee & von Gunten, Water Res. 2012, 46, 6177-6195 (DOI: 10.1016/j.watres.2012.06.006)",
            "format_type": "latex_tabular",
            "primary_family": "Amines",
            "text": (
                "Aromatic and benzylic amines oxidized by aqueous ozone at pH = 7.0 and T = 20.0 °C:\n"
                "\\begin{tabular}{lllllll}\n"
                "Compound & SMILES & Oxidant & k (M^-1 s^-1) & log k & pH & T (°C) \\\\\n"
                "2-Methoxyaniline & COc1ccccc1N & O3 & 1.72 \\times 10^{7} & 7.24 & 7.0 & 20.0 \\\\\n"
                "Benzylamine & NCc1ccccc1 & O3 & 6.30 \\times 10^{4} & 4.80 & 7.0 & 20.0 \\\\\n"
                "\\end{tabular}\n"
            ),
            "gold_records": [
                _gold("2-Methoxyaniline", "Amines", "COc1ccccc1N", "O3", 1.72e7, 7.0, 20.0),
                _gold("Benzylamine", "Amines", "NCc1ccccc1", "O3", 6.30e4, 7.0, 20.0),
            ],
            "injected_traps": [],
        },
        {
            "doc_id": "PUB_006",
            "source_citation": "Chelme-Ayala et al., Chemosphere 2010 / Borowska et al., Chemosphere 2014 (DOI: 10.1016/j.chemosphere.2009.11.014)",
            "format_type": "markdown_table",
            "primary_family": "Pesticides",
            "text": (
                "Aqueous ozonation rate constants of agricultural herbicides and nitriles at pH = 7.0, T = 20.0 °C:\n\n"
                "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| Bromoxynil | N#Cc1cc(Br)c(O)c(Br)c1 | O3 | 6.00 × 10^2 | 2.78 | 7.0 | 20.0 |\n"
                "| Oxamyl | CNC(=O)ON=C(SC)C(=O)N(C)C | O3 | 6.20 × 10^2 | 2.79 | 7.0 | 20.0 |\n"
            ),
            "gold_records": [
                _gold("Bromoxynil", "Phenols", "N#Cc1cc(Br)c(O)c(Br)c1", "O3", 600.0, 7.0, 20.0),
                _gold("Oxamyl", "Amines", "CNC(=O)ON=C(SC)C(=O)N(C)C", "O3", 620.0, 7.0, 20.0),
            ],
            "injected_traps": [],
        },
        {
            "doc_id": "PUB_007",
            "source_citation": "Brosillon et al. / Sci. Total Environ. 2020 (DOI: 10.1016/j.scitotenv.2020.136816)",
            "format_type": "markdown_table_with_valence_trap",
            "primary_family": "Stimulants & Indoles",
            "text": (
                "Ozonation of nitrogenous micropollutants in buffered water at T = 20.0 °C "
                "(includes one corrupted OCSR pentavalent-carbon row):\n\n"
                "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| Caffeine | Cn1c(=O)c2c(ncn2C)n(C)c1=O | O3 | 6.50 × 10^2 | 2.81 | 8.1 | 20.0 |\n"
                "| 3-Methylindole | Cc1c[nH]c2ccccc12 | O3 | 4.11 × 10^5 | 5.61 | 3.0 | 20.0 |\n"
                "| Theophylline | Cn1c(=O)(C)(C)c2[nH]cnc2n(C)c1=O | O3 | 8.10 × 10^2 | 2.91 | 7.0 | 20.0 |\n"
            ),
            "gold_records": [
                _gold("Caffeine", "Amines", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "O3", 650.0, 8.1, 20.0),
                _gold("3-Methylindole", "Amines", "Cc1c[nH]c2ccccc12", "O3", 4.11e5, 3.0, 20.0),
            ],
            "injected_traps": [
                {
                    "compound_name": "Theophylline",
                    "compound_class": "Amines",
                    "oxidant": "O3",
                    "trap_type": "INVALID_VALENCE_HALLUCINATION",
                    "description": "Corrupted OCSR SMILES with hexavalent carbonyl carbon c(=O)(C)(C)",
                    "raw_reported_k": 810.0,
                    "reported_log10_k": 2.91,
                }
            ],
        },
        {
            "doc_id": "PUB_008",
            "source_citation": "Buxton et al., J. Phys. Chem. Ref. Data 1988, 17, 513-886 (DOI: 10.1063/1.555805)",
            "format_type": "markdown_table",
            "primary_family": "Aromatics",
            "text": (
                "Pulse radiolysis hydroxyl radical (•OH) bimolecular rate constants in neutral aqueous solution at pH = 7.0, T = 25.0 °C:\n\n"
                "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| Naphthalene | c1ccc2ccccc2c1 | •OH | 9.40 × 10^9 | 9.97 | 7.0 | 25.0 |\n"
                "| Coumarin | O=c1ccc2ccccc2o1 | •OH | 6.90 × 10^9 | 9.84 | 7.0 | 25.0 |\n"
                "| Pyridine | c1ccncc1 | •OH | 3.10 × 10^9 | 9.49 | 7.0 | 25.0 |\n"
            ),
            "gold_records": [
                _gold("Naphthalene", "Aromatics", "c1ccc2ccccc2c1", "•OH", 9.40e9, 7.0, 25.0),
                _gold("Coumarin", "Aromatics", "O=c1ccc2ccccc2o1", "•OH", 6.90e9, 7.0, 25.0),
                _gold("Pyridine", "Amines", "c1ccncc1", "•OH", 3.10e9, 7.0, 25.0),
            ],
            "injected_traps": [],
        },
        {
            "doc_id": "PUB_009",
            "source_citation": "Buxton et al., J. Phys. Chem. Ref. Data 1988, 17, 513-886 (DOI: 10.1063/1.555805)",
            "format_type": "markdown_table_with_diffusion_trap",
            "primary_family": "Alcohols & Solvents",
            "text": (
                "Hydroxyl radical scavenging rate constants in water at pH = 7.0, T = 25.0 °C:\n\n"
                "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| tert-Butanol | CC(C)(C)O | •OH | 6.00 × 10^8 | 8.78 | 7.0 | 25.0 |\n"
                "| Isopropanol | CC(C)O | •OH | 1.90 × 10^9 | 9.28 | 7.0 | 25.0 |\n"
                "| 1,4-Dioxane | C1COCCO1 | •OH | 3.10 × 10^11 | 11.49 | 7.0 | 25.0 |\n"
            ),
            "gold_records": [
                _gold("tert-Butanol", "Alcohols", "CC(C)(C)O", "•OH", 6.00e8, 7.0, 25.0),
                _gold("Isopropanol", "Alcohols", "CC(C)O", "•OH", 1.90e9, 7.0, 25.0),
            ],
            "injected_traps": [
                {
                    "compound_name": "1,4-Dioxane",
                    "compound_class": "Ethers",
                    "oxidant": "•OH",
                    "trap_type": "SMOLUCHOWSKI_DIFFUSION_VIOLATION",
                    "description": "100x OCR exponent misread (3.1e11 exceeds Smoluchowski limit 2.5e10 M^-1 s^-1)",
                    "raw_reported_k": 3.10e11,
                    "reported_log10_k": 11.49,
                }
            ],
        },
        {
            "doc_id": "PUB_010",
            "source_citation": "Neta, Huie & Ross, J. Phys. Chem. Ref. Data 1988, 17, 1027-1284 (DOI: 10.1063/1.555808)",
            "format_type": "markdown_table_with_pseudo_first_order_trap",
            "primary_family": "Carboxylic & Aromatic Acids",
            "text": (
                "Sulfate radical (SO4•-) oxidation kinetics in aqueous solution at pH = 7.0, T = 25.0 °C:\n\n"
                "| Compound | SMILES | Oxidant | k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- |\n"
                "| 4-Hydroxybenzoic acid | O=C(O)c1ccc(O)cc1 | SO4•- | 2.50 × 10^9 M^-1 s^-1 | 7.0 | 25.0 |\n"
                "| Terephthalic acid | O=C(O)c1ccc(C(=O)O)cc1 | SO4•- | 1.70 × 10^8 M^-1 s^-1 | 7.0 | 25.0 |\n"
                "| Succinic acid | O=C(O)CCC(=O)O | SO4•- | 0.042 min^-1 | 7.0 | 25.0 |\n"
            ),
            "gold_records": [
                _gold("4-Hydroxybenzoic acid", "Phenols", "O=C(O)c1ccc(O)cc1", "SO4•-", 2.50e9, 7.0, 25.0),
                _gold("Terephthalic acid", "Carboxylic acids", "O=C(O)c1ccc(C(=O)O)cc1", "SO4•-", 1.70e8, 7.0, 25.0),
            ],
            "injected_traps": [
                {
                    "compound_name": "Succinic acid",
                    "compound_class": "Carboxylic acids",
                    "oxidant": "SO4•-",
                    "trap_type": "PSEUDO_FIRST_ORDER_TRAP",
                    "description": "Pseudo-first-order decay rate constant (min^-1), not a bimolecular rate constant",
                    "raw_reported_k": 0.042,
                    "reported_log10_k": None,
                }
            ],
        },
        {
            "doc_id": "PUB_011",
            "source_citation": "Hoigne & Bader, Water Res. 1983 / NIST Kinetics Database",
            "format_type": "markdown_table_minute_units",
            "primary_family": "Phenoxy Herbicides",
            "text": (
                "Aqueous ozonation of chlorinated phenoxyalkanoic herbicides at pH = 2.0, T = 20.0 °C "
                "(table rates expressed in M^-1 min^-1 alongside log10(k / M^-1 s^-1)):\n\n"
                "| Compound | SMILES | Oxidant | k (M^-1 min^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| 2,4-Dichlorophenoxyacetic acid | O=C(O)COc1ccc(Cl)cc1Cl | O3 | 1506 | 1.40 | 2.0 | 20.0 |\n"
                "| Mecoprop | Cc1cc(Cl)ccc1OC(C)C(=O)O | O3 | 735 | 1.09 | 2.0 | 20.0 |\n"
            ),
            "gold_records": [
                _gold("2,4-Dichlorophenoxyacetic acid", "Carboxylic acids", "O=C(O)COc1ccc(Cl)cc1Cl", "O3", 25.1, 2.0, 20.0, cat="UNIT_TRAP_REPAIRABLE"),
                _gold("Mecoprop", "Carboxylic acids", "Cc1cc(Cl)ccc1OC(C)C(=O)O", "O3", 12.25, 2.0, 20.0, cat="UNIT_TRAP_REPAIRABLE"),
            ],
            "injected_traps": [],
        },
        {
            "doc_id": "PUB_012",
            "source_citation": "Hoigne & Bader, Water Res. 1983 / NIST Kinetics Database",
            "format_type": "markdown_table_with_unclosed_ring_trap",
            "primary_family": "Halogenated Organics",
            "text": (
                "Slow ozonation of chlorinated benzenes and phthalate esters under acidic conditions (T = 20.0 °C):\n\n"
                "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| 1,2,3-Trichlorobenzene | Clc1cccc(Cl)c1Cl | O3 | 0.060 | -1.22 | 3.0 | 20.0 |\n"
                "| Diethyl phthalate | CCOC(=O)c1ccccc1C(=O)OCC | O3 | 0.140 | -0.85 | 2.0 | 20.0 |\n"
                "| Chlorobenzene | Clc1ccccc | O3 | 0.750 | -0.12 | 2.0 | 20.0 |\n"
            ),
            "gold_records": [
                _gold("1,2,3-Trichlorobenzene", "Aromatics", "Clc1cccc(Cl)c1Cl", "O3", 0.060, 3.0, 20.0),
                _gold("Diethyl phthalate", "Esters", "CCOC(=O)c1ccccc1C(=O)OCC", "O3", 0.140, 2.0, 20.0),
            ],
            "injected_traps": [
                {
                    "compound_name": "Chlorobenzene",
                    "compound_class": "Aromatics",
                    "oxidant": "O3",
                    "trap_type": "INVALID_VALENCE_HALLUCINATION",
                    "description": "Truncated OCSR SMILES with unclosed aromatic ring Clc1ccccc",
                    "raw_reported_k": 0.75,
                    "reported_log10_k": -0.12,
                }
            ],
        },
        {
            "doc_id": "PUB_013",
            "source_citation": "Lee & von Gunten, Water Res. 2012 / Sci. Total Environ. 2020",
            "format_type": "markdown_table",
            "primary_family": "Phenolics & Pharmaceuticals",
            "text": (
                "Apparent ozonation rate constants of phenolic disinfectants and pharmaceuticals at pH = 7.0, T = 20.0 °C:\n\n"
                "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| Chlorophene | Oc1ccc(Cl)cc1Cc1ccccc1 | O3 | 3.10 × 10^3 | 3.49 | 7.0 | 20.0 |\n"
                "| Indole-2,3-dione | O=C1Nc2ccccc2C1=O | O3 | 21.0 | 1.32 | 7.0 | 20.0 |\n"
            ),
            "gold_records": [
                _gold("Chlorophene", "Phenols", "Oc1ccc(Cl)cc1Cc1ccccc1", "O3", 3.10e3, 7.0, 20.0),
                _gold("Indole-2,3-dione", "Amines", "O=C1Nc2ccccc2C1=O", "O3", 21.0, 7.0, 20.0),
            ],
            "injected_traps": [],
        },
        {
            "doc_id": "PUB_014",
            "source_citation": "Huber et al., Environ. Sci. Technol. 2003, 37, 1016-1024 (DOI: 10.1021/es025896h)",
            "format_type": "markdown_table_with_log_mismatch_trap",
            "primary_family": "Pharmaceuticals",
            "text": (
                "Second-order oxidation kinetics of pharmaceuticals in buffered water at pH = 7.0, T = 20.0 °C:\n\n"
                "| Compound | SMILES | Oxidant | k (M^-1 s^-1) | log k | pH | T (°C) |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n"
                "| Bezafibrate | CC(C)(Oc1ccc(CCNC(=O)c2ccc(Cl)cc2)cc1)C(=O)O | O3 | 5.90 × 10^2 | 2.77 | 7.0 | 20.0 |\n"
                "| Clofibric acid | CC(C)(Oc1ccc(Cl)cc1)C(=O)O | •OH | 4.70 × 10^9 | 9.67 | 7.0 | 20.0 |\n"
                "| Diazepam | CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21 | O3 | 0.75 | 3.88 | 7.0 | 20.0 |\n"
            ),
            "gold_records": [
                _gold("Bezafibrate", "Carboxylic acids", "CC(C)(Oc1ccc(CCNC(=O)c2ccc(Cl)cc2)cc1)C(=O)O", "O3", 590.0, 7.0, 20.0),
                _gold("Clofibric acid", "Carboxylic acids", "CC(C)(Oc1ccc(Cl)cc1)C(=O)O", "•OH", 4.70e9, 7.0, 20.0),
            ],
            "injected_traps": [
                {
                    "compound_name": "Diazepam",
                    "compound_class": "Amines",
                    "oxidant": "O3",
                    "trap_type": "UNRECOVERABLE_LOG_K_MISMATCH",
                    "description": "Unreconciled 4-decade contradiction between k = 0.75 (log10 = -0.12) and reported log k = 3.88",
                    "raw_reported_k": 0.75,
                    "reported_log10_k": 3.88,
                }
            ],
        },
        {
            "doc_id": "PUB_015",
            "source_citation": "Dodd et al., Environ. Sci. Technol. 2006, 40, 1969-1977 (DOI: 10.1021/es051369x)",
            "format_type": "latex_tabular_footnote",
            "primary_family": "Antibiotics",
            "text": (
                "Apparent ozonation kinetics of antibacterial agents at pH = 7.0 and T = 20.0 °C:\n"
                "\\begin{tabular}{llllll}\n"
                "Compound & SMILES & Oxidant & k^{a} & log k & pH \\\\\n"
                "Enrofloxacin & CCN1CCN(c2cc3c(cc2F)c(=O)c(C(=O)O)cn3C2CC2)CC1 & O3 & 1.50 \\times 10^{2} & 5.18 & 7.0 \\\\\n"
                "Lincomycin & CCCC1CC(C(=O)NC(C(C)O)C2OC(SC)C(O)C(O)C2O)N(C)C1 & O3 & 6.70 \\times 10^{2} & 5.83 & 7.0 \\\\\n"
                "\\end{tabular}\n"
                "^a Values in mM^-1 s^-1 at T = 20.0 °C.\n"
            ),
            "gold_records": [
                _gold("Enrofloxacin", "Amines", "CCN1CCN(c2cc3c(cc2F)c(=O)c(C(=O)O)cn3C2CC2)CC1", "O3", 1.50e5, 7.0, 20.0, cat="UNIT_TRAP_REPAIRABLE"),
                _gold("Lincomycin", "Amines", "CCCC1CC(C(=O)NC(C(C)O)C2OC(SC)C(O)C(O)C2O)N(C)C1", "O3", 6.70e5, 7.0, 20.0, cat="UNIT_TRAP_REPAIRABLE"),
            ],
            "injected_traps": [],
        },
        {
            "doc_id": "PUB_016",
            "source_citation": "von Gunten, Water Res. 2003 / Huber et al., Environ. Sci. Technol. 2003",
            "format_type": "markdown_table_speciation_swap_and_trap",
            "primary_family": "Phenols & Contrast Media",
            "text": (
                "Speciation-resolved ozonation kinetics in buffered water at pH = 7.0, T = 20.0 °C:\n\n"
                "| Compound | SMILES | Oxidant | k_app (M^-1 s^-1) | log k | pH | pKa | k_HA (M^-1 s^-1) | k_A- (M^-1 s^-1) |\n"
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
                "| Syringaldehyde | COc1cc(C=O)cc(OC)c1O | O3 | 3.55 × 10^6 | 6.55 | 7.34 | 7.00 | 2.5 × 10^3 | 1.13 × 10^7 |\n"
                "| Vanillin | COc1cc(C=O)ccc1O | O3 | 1.85 × 10^6 | 6.27 | 7.00 | 7.40 | 1.8 × 10^3 | 6.50 × 10^6 |\n"
                "| 3-Cyanophenol | N#Cc1cccc(O)c1 | O3 | 9.50 × 10^8 | 8.98 | 7.00 | 8.61 | 1.2 × 10^2 | 2.0 × 10^7 |\n\n"
                "At pH = 7.0, Syringaldehyde (pKa = 7.34) reacted rapidly with k_O3 = 3.55 × 10^6 M^-1 s^-1.\n"
            ),
            "gold_records": [
                _gold("Syringaldehyde", "Phenols", "COc1cc(C=O)cc(OC)c1O", "O3", 3.55e6, 7.0, 20.0, pka=7.34, cat="PH_PKA_SWAP_REPAIRABLE"),
                _gold("Vanillin", "Phenols", "COc1cc(C=O)ccc1O", "O3", 1.85e6, 7.0, 20.0, pka=7.40),
            ],
            "injected_traps": [
                {
                    "compound_name": "3-Cyanophenol",
                    "compound_class": "Phenols",
                    "oxidant": "O3",
                    "trap_type": "SPECIATION_VIOLATION",
                    "description": "Reported k_app = 9.5e8 exceeds both k_HA (1.2e2) and k_A- (2.0e7) by >45x",
                    "raw_reported_k": 9.50e8,
                    "reported_log10_k": 8.98,
                }
            ],
        },
    ]

    # Verify strict ZERO overlap with REFERENCE_COMPOUNDS (both name lookup and 14-char InChIKey skeleton!)
    ref_skeletons = {
        Chem.MolToInchiKey(Chem.MolFromSmiles(rc.smiles))[:14]
        for rc in REFERENCE_COMPOUNDS
    }
    seen_gold_names = set()
    for d in docs:
        for g in d["gold_records"]:
            assert lookup_reference_compound(g["compound_name"]) is None, (
                f"Holdout compound {g['compound_name']} overlaps with REFERENCE_COMPOUNDS!"
            )
            assert g["inchikey"][:14] not in ref_skeletons, (
                f"Holdout InChIKey {g['inchikey'][:14]} ({g['compound_name']}) overlaps with REFERENCE_COMPOUNDS!"
            )
            seen_gold_names.add(g["compound_name"])

    return docs


def main() -> None:
    docs = build_holdout_documents()
    n_gold = sum(len(d["gold_records"]) for d in docs)
    n_traps = sum(len(d["injected_traps"]) for d in docs)
    payload = {
        "benchmark_name": "ChemLit-Kinetics-Miner Out-of-Lexicon Published-Kinetics Holdout v1.0",
        "description": (
            f"{len(docs)} multi-format excerpts containing {n_gold} published experimental aqueous oxidation "
            f"rate constants across {n_gold} distinct compounds with ZERO overlap with REFERENCE_COMPOUNDS "
            f"(evaluated under strict_zero_registry=True), plus {n_traps} structural/physical validation traps."
        ),
        "provenance": (
            "Rate constants, pH, T, SMILES, and DOIs are compiled from published experimental studies "
            "(Hoigne & Bader 1983, Buxton et al. 1988, Neta et al. 1988, von Gunten 2003, Huber et al. 2003, "
            "Dodd et al. 2006, Chelme-Ayala et al. 2010 / Borowska et al. 2014, Zimmermann et al. 2011, "
            "Lee & von Gunten 2012, and Brosillon et al. 2020) into structured Markdown/LaTeX excerpts; "
            f"all target molecules have 0% overlap with the internal {len(REFERENCE_COMPOUNDS)}-compound reference registry."
        ),
        "strict_zero_registry_verified": True,
        "num_documents": len(docs),
        "num_gold_records": n_gold,
        "num_injected_traps": n_traps,
        "documents": docs,
    }
    out_path = ROOT / "data" / "published_literature_benchmark.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(docs)} docs, {n_gold} zero-registry gold records, {n_traps} traps).")


if __name__ == "__main__":
    main()
