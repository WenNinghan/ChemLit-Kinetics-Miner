# ChemLit-Kinetics-Miner

Extracting aqueous oxidation rate constants ($`k_{\mathrm{O_3}}`$, $`k_{\bullet\mathrm{OH}}`$, $`k_{\mathrm{SO_4^{\bullet-}}}`$, $`k_{\mathrm{ClO^\bullet}}`$) from tables and prose introduces recurring errors: invalid chemical valences, millimolar or per-minute unit shifts, exponent misreads, and transposed $`\mathrm{pH}`$/$`\mathrm{p}K_a`$ columns. This repository pairs deterministic and language-model extraction with RDKit structure sanitization, unit normalization, Smoluchowski diffusion bounds, and Henderson–Hasselbalch speciation checks.

## 1. Domain validation rules

1. **Structure sanitization (`chemlit_miner/chem_validator.py`)**: Candidate SMILES are parsed with RDKit (`DetectChemistryProblems` + `SanitizeMol` + `AssignStereochemistry`) to reject pentavalent carbons or nitrogens and unclosed rings, producing canonical SMILES and 27-character `InChIKey` identifiers.
2. **Second-order unit conversion and logarithmic parity**: Rate constants are converted to $`\mathrm{M^{-1}s^{-1}}`$ ($`1\;\mathrm{mM^{-1}s^{-1}} = 10^3\;\mathrm{M^{-1}s^{-1}}`$, $`1\;\mathrm{M^{-1}min^{-1}} = \frac{1}{60}\;\mathrm{M^{-1}s^{-1}}`$, $`1\;\mathrm{cm^3\,molecule^{-1}s^{-1}} = 10^{-3}N_{\mathrm{A}}\;\mathrm{M^{-1}s^{-1}}`$). Pseudo-first-order units ($`\mathrm{s^{-1}}`$, $`\mathrm{min^{-1}}`$) are rejected. When $`\log_{10} k`$ is also reported, candidates must satisfy $`\lvert \log_{10} k_{\mathrm{norm}} - \text{reported }\log_{10} k \rvert \le 0.08`$.
3. **Diffusion and temperature bounds**: Bimolecular aqueous rate constants must satisfy $`0 \lt k_{\mathrm{norm}} \le 2.5 \times 10^{10}\;\mathrm{M^{-1}s^{-1}}`$ and $`T_{\mathrm{K}} = T_{^\circ\mathrm{C}} + 273.15 \gt 0`$.
4. **Acid–base speciation (`verify_speciation_physics`)**: When intrinsic species rate constants and $`\mathrm{p}K_a`$ values are given, apparent rates are checked against monoprotic or diprotic speciation:

```math
k_{\mathrm{app}}(\mathrm{pH}) = \alpha_0(\mathrm{pH})\,k_{\mathrm{HA}} + \alpha_1(\mathrm{pH})\,k_{\mathrm{A^-}}, \qquad \alpha_1(\mathrm{pH}) = \frac{1}{1 + 10^{\mathrm{p}K_a - \mathrm{pH}}}.
```

If a table row fails under reported $`(\mathrm{pH}, \mathrm{p}K_a)`$ but satisfies the relation after swapping the two columns and agrees with prose $`\mathrm{p}K_a`$, the columns are unswapped and logged as `AUTO_REPAIRED`.

---

## 2. Live multi-family evaluation, paired inference, and lexicon dependence

`scripts/run_live_llm_evaluation.py` evaluates three language-model families (`deepseek-flash`, `qwen3.8-flash`, `glm-5.3-flash`; 192 cached `/v1/messages` calls, zero truncated responses) across two datasets while separating pure LLM auditing from deterministic parser fallback:

- **48 constructed diagnostic excerpts** (`data/benchmark_corpus.json`, 80 target records and 18 injected traps across six chemical classes). Half of the tables omit inline SMILES and list compound names only.
- **16 out-of-lexicon published-kinetics excerpts** (`data/published_literature_benchmark.json`, 34 rate constants and 6 traps compiled from von Gunten 2003, Buxton et al. 1988, Neta et al. 1988, Huber et al. 2003, Dodd et al. 2006, Real et al. 2009, and Lee & von Gunten 2010), with zero `InChIKey` overlap against the internal 44-compound lexicon and inline SMILES included in the source excerpts.

### 2.1 Four-stage ablation and zero-lexicon sensitivity on the 48 constructed excerpts

| Model family | 1. Raw LLM F1 (traps blocked) | 2. + RDKit gate F1 (traps blocked) | 3. + Physics auditor F1, no parser fallback | 4. Hybrid miner F1 (traps absent) | Stage 3 with `strict_zero_registry=True` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `deepseek-flash` | 78.3% (0/18) | 81.4% (7/18) | 93.2% (17/18) | 93.8% (18/18) | 61.2% (37 TP, 4 FP, 43 FN) |
| `qwen3.8-flash` | 84.4% (0/17) | 87.9% (7/17) | 98.2% (16/17) | 98.8% (18/18) | 63.9% (39 TP, 3 FP, 41 FN) |
| `glm-5.3-flash` | 84.6% (0/16) | 89.0% (7/16) | 95.1% (15/16) | 95.7% (18/18) | 61.8% (38 TP, 5 FP, 42 FN) |

Across all six pre-specified excerpt-paired contrasts (two-sided Wilcoxon signed-rank tests on per-excerpt error counts with Holm adjustment across the six tests; 10,000-resample paired cluster bootstrap for F1 differences), adding the physics auditor without parser fallback improved F1 over both raw LLM outputs (+10.6 to +14.9 percentage points, Holm-adjusted $`p \le 9.0 \times 10^{-5}`$) and the RDKit-only gate (+6.2 to +11.8 percentage points, Holm-adjusted $`p \le 0.0020`$), while rejecting **zero valid target records** across all three models (`results/live_llm_miner_benchmark.json`).

The rightmost column isolates a structural limitation: when the internal 44-compound reference lexicon is disabled (`strict_zero_registry=True`) on excerpts that omit inline SMILES, recall drops from 93.8–100.0% to 46.2–48.8% (F1 61.2–63.9% for LLMs and 62.7% for the deterministic parser), because common pollutant names without inline structures require an external name-to-structure resolver (e.g., OPSIN or PubChem) to establish exact `InChIKey` identity.

![Multi-family stages, zero-lexicon holdout, and paired bootstrap contrasts](assets/live_llm_and_unseen_holdout.png)

### 2.2 Out-of-lexicon holdout with inline SMILES (`strict_zero_registry=True`, 16 excerpts)

| Pipeline (`strict_zero_registry=True`) | Precision | Recall | F1 | Traps blocked / absent |
| :--- | ---: | ---: | ---: | ---: |
| Deterministic baseline (no audit) | 67.5% | 79.4% | 73.0% | 0/6 |
| Deterministic + RDKit gate | 81.6% | 91.2% | 86.1% | 2/6 |
| Deterministic full auditor | 100.0% | 94.1% | 97.0% | 6/6 |
| Pure LLM raw (`deepseek` / `qwen` / `glm`) | 85.0% | 100.0% | 91.9% | 0/6 |
| Pure LLM + RDKit gate (no parser fallback) | 89.5% | 100.0% | 94.4% | 2/6 |
| Pure LLM + RDKit + physics auditor (no fallback) | 100.0% | 100.0% | 100.0% | 6/6 |

When inline SMILES are present in the excerpt text, all three language models extract narrative prose and LaTeX `\times` expressions missed by deterministic regular expressions (34/34 vs. 32/34 targets), and the zero-lexicon physics auditor removes all six structural, unit, diffusion, and speciation traps. Direct extraction from multi-page scanned PDFs and external chemical-name resolution are not covered by these excerpts.

---

## 3. Deterministic diagnostics on the 48 constructed fixtures

![Deterministic ablation with and without internal lexicon](assets/pipeline_ablation_f1_hallucination.png)

![Logarithmic rate parity and candidate disposition](assets/unit_and_pH_consistency_audit.png)

![Monoprotic and diprotic speciation checks](assets/speciation_physics_verification.png)

![Constructed failure modes by chemical class and stage](assets/provenance_error_taxonomy.png)

---

## 4. Command-line, MCP server, and reproducibility

`chemlit_miner` provides a CLI (`extract`, `validate`, `speciation`, `mcp`) and a stdio JSON-RPC 2.0 Model Context Protocol server (`chemlit_miner/mcp_server.py`).

```bash
pip install -e ".[dev]"
pytest -q

# Replay cached multi-family LLM evaluations and paired statistical tests offline
python scripts/run_live_llm_evaluation.py --cached-only

# Rebuild deterministic fixture scores and regenerate all five 600-DPI figures
python scripts/run_evaluation.py
python scripts/generate_figures.py
```

## License

MIT License (`LICENSE`).
