# ChemLit-Kinetics-Miner

Extracting aqueous oxidation rate constants ($`k_{\mathrm{O_3}}`$, $`k_{\bullet\mathrm{OH}}`$, $`k_{\mathrm{SO_4^{\bullet-}}}`$, $`k_{\mathrm{ClO^\bullet}}`$) from tables and prose introduces recurring errors: invalid chemical valences, millimolar or per-minute unit shifts, exponent misreads, and transposed $`\mathrm{pH}`$/$`\mathrm{p}K_a`$ columns. This repository pairs deterministic and pluggable language-model extraction (`extractor='deterministic' | 'llm' | 'hybrid'`) with RDKit structure sanitization, case-sensitive SI unit normalization, Smoluchowski diffusion bounds, and Henderson–Hasselbalch speciation checks.

## 1. Domain validation rules

1. **Structure sanitization (`chemlit_miner/chem_validator.py`)**: Candidate SMILES are parsed with RDKit (`DetectChemistryProblems` + `SanitizeMol` + `AssignStereochemistry`) to reject pentavalent carbons or nitrogens, unclosed single- and two-digit (`%nn`) rings, wildcard dummy atoms (`*`), and invalid/empty `InChIKey` values, producing canonical isomeric SMILES and 27-character `InChIKey` identifiers.
2. **Second-order unit conversion and logarithmic parity**: Rate constants are converted with case-sensitive SI molarity prefixes to $`\mathrm{M^{-1}s^{-1}}`$ ($`1\;\mathrm{mM^{-1}s^{-1}} = 10^3\;\mathrm{M^{-1}s^{-1}}`$, $`1\;\mu\mathrm{M^{-1}s^{-1}} = 10^6\;\mathrm{M^{-1}s^{-1}}`$, $`1\;\mathrm{M^{-1}min^{-1}} = \frac{1}{60}\;\mathrm{M^{-1}s^{-1}}`$, $`1\;\mathrm{cm^3\,molecule^{-1}s^{-1}} = 10^{-3}N_{\mathrm{A}}\;\mathrm{M^{-1}s^{-1}}`$). Pseudo-first-order units ($`\mathrm{s^{-1}}`$, $`\mathrm{min^{-1}}`$) and unphysical prefixes (e.g., megamolar `MM`) are rejected without populating canonical second-order values. When $`\log_{10} k`$ is also reported, finite candidates must satisfy $`\lvert \log_{10} k_{\mathrm{norm}} - \text{reported }\log_{10} k \rvert \le 0.08`$.
3. **Diffusion and temperature bounds**: Bimolecular aqueous rate constants must satisfy $`0 \lt k_{\mathrm{norm}} \le 2.5 \times 10^{10}\;\mathrm{M^{-1}s^{-1}}`$ and $`T_{\mathrm{K}} = T_{^\circ\mathrm{C}} + 273.15 \gt 0`$ within liquid aqueous kinetic bounds ($`-5^\circ\mathrm{C} \le T \le 105^\circ\mathrm{C}`$). Source-corroborated Kelvin entries mistakenly placed in a Celsius field (e.g., $`293.15\;\mathrm{K} \to 20.0^\circ\mathrm{C}`$) are converted and logged as `AUTO_REPAIRED`.
4. **Acid–base speciation (`verify_speciation_physics`)**: When intrinsic species rate constants ($`k_{\mathrm{HA}}`$, $`k_{\mathrm{A^-}}`$, and diprotic $`k_{\mathrm{A^{2-}}}`$) and $`\mathrm{p}K_a`$ values are given, apparent rates are checked in overflow-free log-space against monoprotic or diprotic speciation:

```math
k_{\mathrm{app}}(\mathrm{pH}) = \alpha_0(\mathrm{pH})\,k_{\mathrm{HA}} + \alpha_1(\mathrm{pH})\,k_{\mathrm{A^-}}, \qquad \alpha_1(\mathrm{pH}) = \frac{1}{1 + 10^{\mathrm{p}K_a - \mathrm{pH}}}.
```

Dominant protonation states (`neutral_HA`, `anionic_A-`, `dianionic_A2-`, `cationic_BH+`, `neutral_B`, `zwitterion`) are inferred via RDKit SMARTS ionizable-group detection rather than coarse family labels. If a table row fails under reported $`(\mathrm{pH}, \mathrm{p}K_a)`$ (accounting for both $`\mathrm{p}K_{a1}`$ and diprotic $`\mathrm{p}K_{a2}`$), satisfies the relation after swapping the two columns, and is corroborated by independent prose $`(\mathrm{pH}, \mathrm{p}K_a)`$ or reference $`\mathrm{p}K_a`$ (multi-source corroboration required), the columns are unswapped and logged as `AUTO_REPAIRED`. Intra-document candidates are grouped and reconciled by condition tuple $`(\text{compound}, \text{oxidant}, \mathrm{pH}, T)`$ to preserve multi-pH tables, deduplicate agreeing table+prose spans, and reject unresolved conflicts.

---

## 2. Multi-family LLM evaluation (cached offline replay), paired inference, and lexicon dependence

`scripts/run_live_llm_evaluation.py` evaluates three language-model families (`deepseek-flash`, `qwen3.8-flash`, `glm-5.3-flash`; 192 archived `/v1/messages` calls in `results/live_llm_extraction_traces.jsonl`, zero truncated responses, replayed deterministically offline via `--cached-only`) across two datasets while separating pure LLM auditing from deterministic parser fallback:

- **48 constructed diagnostic excerpts** (`data/benchmark_corpus.json`, 80 target records and 18 injected traps across six chemical families). Nearly half of the excerpts (23/48; 41/80 targets) omit inline SMILES and list compound names only.
- **16 out-of-lexicon published-kinetics excerpts** (`data/published_literature_benchmark.json`, 34 rate constants and 6 traps compiled from Hoigne & Bader 1983, Buxton et al. 1988, Neta et al. 1988, von Gunten 2003, Huber et al. 2003, Dodd et al. 2006, Chelme-Ayala et al. 2010 / Borowska et al. 2014, Zimmermann et al. 2011, Lee & von Gunten 2012, and Brosillon et al. 2020), with zero `InChIKey` connectivity overlap against the internal 56-compound reference lexicon and inline SMILES included in the source excerpts.

### 2.1 Four-stage ablation and zero-lexicon sensitivity on the 48 constructed excerpts

| Model family | 1. Raw LLM F1 (traps blocked) | 2. + RDKit gate F1 (traps blocked) | 3. + Physics auditor F1, no parser fallback (traps blocked) | 4. Hybrid miner F1 (traps absent) | Stage 3 with `strict_zero_registry=True` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `deepseek-flash` | 78.3% (0/18) | 81.4% (7/18) | 100.0% (18/18) | 100.0% (18/18) | 62.7% (37 TP, 1 FP, 43 FN) |
| `qwen3.8-flash` | 84.4% (0/17) | 87.9% (7/17) | 100.0% (17/17) | 100.0% (18/18) | 65.0% (39 TP, 1 FP, 41 FN) |
| `glm-5.3-flash` | 84.6% (0/16) | 89.0% (7/16) | 98.7% (16/16) | 100.0% (18/18) | 63.3% (38 TP, 2 FP, 42 FN) |

In Stage 3 (`llm_pure_auditor`), **18/18 traps are absent from accepted outputs across all three model families** (`18/18`, `17/17`, and `16/16` proposed traps blocked, respectively). On `glm-5.3-flash`, Stage 3 intentionally rejects two targets (`DOC_012`, `DOC_014`) where the LLM guessed invalid SMILES from memory on name-only tables; Stage 4 recovers both by discarding ungrounded non-verbatim SMILES absent from the source excerpt.

Across all six pre-specified excerpt-paired contrasts (two-sided Wilcoxon signed-rank tests and exact two-sided sign tests on per-excerpt error counts with unrounded float64 Holm adjustment across the six tests; 10,000-resample shared paired cluster bootstrap for micro-F1 differences), adding the physics auditor without parser fallback improved observed micro-F1 over both raw LLM outputs (**+14.1 to +21.7 percentage points**, Holm-adjusted Wilcoxon $`p \le 3.3 \times 10^{-5}`$, exact sign test Holm $`p \le 9.5 \times 10^{-7}`$) and the RDKit-only gate (**+9.7 to +18.6 percentage points**, Holm-adjusted Wilcoxon $`p \le 4.5 \times 10^{-4}`$, exact sign test Holm $`p \le 6.1 \times 10^{-5}`$), while losing **zero valid target records** across all three models (`results/live_llm_miner_benchmark.json`).

The rightmost column isolates a structural limitation under true zero-registry operation (with internal 56-compound lookup disabled in both parser and validator): on excerpts that omit inline SMILES, recall drops from 97.5–100.0% to **46.2–48.8%** (F1 **62.7–65.0%** for LLMs and **62.7%** for the deterministic parser), and a name–SMILES skeleton mismatch using a chemically valid wrong structure (`DOC_022`, `Sulfathiazole` paired with benzene `c1ccccc1`, yielding 17/18 traps absent) cannot be detected without an external name-to-structure resolver (e.g., OPSIN or PubChem) to establish exact `InChIKey` identity.

![Multi-family stages, zero-lexicon holdout, and paired bootstrap contrasts](assets/live_llm_and_unseen_holdout.png)

### 2.2 Out-of-lexicon holdout with inline SMILES (`strict_zero_registry=True`, 16 excerpts, 34 targets)

| Pipeline (`strict_zero_registry=True`) | Precision | Recall | F1 | Traps blocked / absent |
| :--- | ---: | ---: | ---: | ---: |
| Deterministic baseline (no audit) | 67.5% | 79.4% | 73.0% | 0/6 |
| Deterministic + RDKit gate | 81.6% | 91.2% | 86.1% | 2/6 |
| Deterministic full auditor | 100.0% | 100.0% | 100.0% | 6/6 |
| Pure LLM raw (`deepseek` / `qwen` / `glm`) | 85.0% | 100.0% | 91.9% | 0/6 |
| Pure LLM + RDKit gate (no parser fallback) | 89.5% | 100.0% | 94.4% | 2/6 |
| Pure LLM + RDKit + physics auditor (no fallback) | 100.0% | 100.0% | 100.0% | 6/6 |

When inline SMILES are present in the excerpt text, both the deterministic parser (handling Markdown/LaTeX tables, LaTeX `k^{a}` per-marker footnotes such as `PUB_015`, and document-anchored prose matching such as `PUB_016` without lexicon leakage) and all three language-model families recover all **34/34** targets, and the zero-lexicon physics auditor removes all **6/6** structural, unit, diffusion, and speciation traps. Direct OCR from multi-page scanned PDFs and external chemical-name resolution are outside the scope of these curated excerpts.

---

## 3. Deterministic diagnostics on the 48 constructed excerpts

On `data/benchmark_corpus.json` (48 excerpts, 80 targets, 18 traps; `results/miner_benchmark.json`), the deterministic progression achieves:

- **Baseline parse**: Precision **60.2%**, Recall **70.0%**, F1 **64.7%** (0/18 traps rejected)
- **+ RDKit gate**: Precision **70.8%**, Recall **78.8%**, F1 **74.6%** (7/18 traps rejected)
- **Full auditor**: Precision **100.0%**, Recall **100.0%**, F1 **100.0%** (80/80 targets; 57 verified clean, 23 auto-repaired, **18/18 traps rejected**; 100.0% exact span & `InChIKey` provenance)

![Deterministic ablation with and without internal lexicon](assets/pipeline_ablation_f1_hallucination.png)

![Logarithmic rate parity and candidate disposition](assets/unit_and_pH_consistency_audit.png)

![Monoprotic and diprotic speciation checks](assets/speciation_physics_verification.png)

![Constructed failure modes by chemical class and stage](assets/provenance_error_taxonomy.png)

---

## 4. Command-line, MCP server, and reproducibility

`chemlit_miner` provides a CLI (`extract`, `validate`, `speciation`, `mcp`, supporting `--strict-zero-registry` and diprotic `--pka2`/`--k-a2-minus` flags) and a binary-framed stdio JSON-RPC 2.0 Model Context Protocol server (`chemlit_miner/mcp_server.py`, exact UTF-8 byte `Content-Length` and NDJSON).

```bash
pip install -e ".[dev]"
pytest -q

# Replay 192 cached multi-family LLM evaluations and paired statistical tests offline (no API calls)
python scripts/run_live_llm_evaluation.py --cached-only

# Rebuild deterministic fixture scores and regenerate all five 600-DPI figures
python scripts/run_evaluation.py
python scripts/generate_figures.py
```

## License

MIT License (`LICENSE`).
