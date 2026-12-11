# OversightVLM — Dual-Uncertainty, Fatigue-Aware Human Oversight for Multimodal VLMs

A pure-PyTorch Vision-Language Model prototype paired with a decoupled Dual-Uncertainty Oversight Head, val-fitted calibration baselines (Temperature Scaling & Split Conformal LAC), an analytical Headroom fatigue-aware human-capacity router, a zero-shortcut 4-regime diagnostic eval suite, and a FastAPI AgentX Oversight Dashboard.

## Research Inspirations & Prototype Adaptations

*Scope & framing note: The components below are compact prototype adaptations inspired by the cited papers—not full paper reproductions. Specifically, **Headroom** is an analytical fatigue simulation with hardcoded parameters (no human subjects), **Rep2Act** is adapted as a mid-layer hidden-state MLP probe, and **SAFE** is adapted as a zero-image top-token log-prob gap.*

| Component | Paper Inspiration | Prototype Adaptation |
| :--- | :--- | :--- |
| **Pure-PyTorch VLM Backbone** | `nanoVLM` / **SmolVLM** (`arXiv:2504.05299`) + **PaliGemma** (`arXiv:2407.07726`) | `PatchVisionEncoder` + `PixelShuffleProjector` (4x spatial-to-channel compression) + Prefix-LM causal decoder + strict backbone-frozen custom `LoRALinear` (`src/oversight_vlm/models/nano_vlm.py`) |
| **Visual Epistemic Uncertainty** | **On Epistemic Uncertainty of Visual Tokens** (NeurIPS 2025, `arXiv:2510.09008`) + **VCD** (`arXiv:2311.16922`) + **SAFE** (`arXiv:2609.16646`) | Early vision-encoder perturbation drift + clean-vs-noised VCD KL-divergence + zero-image top-token log-prob gap (prototype adaptation of SAFE) |
| **Latent Answerability Probing** | **From Knowing to Abstaining / Rep2Act** (`arXiv:2609.32653`) + **VL-Calibration** (ACL 2026, `arXiv:2604.09529`) | `DualUncertaintyOversightHead` mid-layer hidden-state (`h_mid`) MLP probe fused with decoupled visual scalars (prototype adaptation of Rep2Act; `src/oversight_vlm/models/oversight_head.py`) |
| **Calibration & Conformal Baselines** | **VLM-Uncertainty-Bench** (`arXiv:2402.14418`) & **The Art of Saying "Maybe"** (EACL 2026, `arXiv:2509.13379`) | Val-fitted 1-parameter `TemperatureScaler` (`src/oversight_vlm/oversight/calibration.py`) + distribution-free `SplitConformalLAC` with finite-sample $1-\alpha$ coverage and `UAcc` |
| **Fatigue-Aware Human Oversight** | **Oversight Has a Capacity / Headroom** (`arXiv:2606.08919`) | Analytical fatigue simulation with hardcoded parameters (no human subjects) + val-selected operating rate `r*_val` + 4-way AgentX router (`src/oversight_vlm/oversight/headroom_router.py`) |
| **Surgical Eval Suite** | **VLMs Are Blind** (`2407.06581`), **HallusionBench** (`2310.14566`), **MM-UPD** (`2403.20331`), **How Murky** (`2610.22981`) | Strictly disjoint 4-way `train`/`cal`/`val`/`test` splits across 4 orthogonal diagnostic regimes (`clean`, `degraded_occluded`, `hint_prior`, `unsolvable_ivqd`) with automated BoW shortcut audits (`src/oversight_vlm/data/surgical_suite.py`) |
| **Research Integrity Audit** | **DoNotSabotage** (Pietro Schirano / `claude-research-guard`) | Zero-dependency AST + SHA-256 cryptographic manifest auditor (`scripts/do_not_sabotage_audit.py`) |

## Quickstart

```bash
# 1. Run deterministic CPU unit, regression, API & audit tests (17/17 pass)
.venv/Scripts/python.exe -m pytest -p no:cacheprovider -v

# 2. Train pure-PyTorch NanoVLM + strict LoRA + DualUncertaintyOversightHead & evaluate on frozen test set
.venv/Scripts/python.exe -m oversight_vlm.train

# 3. Run DoNotSabotage-v2 AST + SHA-256 research integrity audit
.venv/Scripts/python.exe scripts/do_not_sabotage_audit.py

# 4. Launch AgentX & Research Hub Oversight Dashboard (with persisted local triage notes)
.venv/Scripts/uvicorn.exe web.server:app --host 127.0.0.1 --port 8000
```

## Generated Artifacts

- `artifacts/experiment_results.json` — Frozen 4-way split metadata, training curves, val-fitted calibrators, headline metrics, paired bootstrap 95% CIs, shortcut audit, and Headroom results
- `artifacts/test_samples.json` — Per-sample held-out telemetry (`N=240`) enabling independent metric recomputation
- `artifacts/failure_mode_report.md` — Research Hub Markdown failure-mode & calibration report
- `artifacts/audit_manifest.json` — SHA-256 verified `DoNotSabotage-v2` integrity manifest (`13` files audited, `0` findings)
- `artifacts/oversight_vlm_checkpoint.pt` — Trained PyTorch `NanoVLM` + `DualUncertaintyOversightHead` weights
- `artifacts/review_notes.jsonl` — Append-only local human triage notes persisted by `GET/POST /api/reviews` (isolated from frozen benchmark artifacts)

## Latest Verified Results (`1.47M` Base -> `1.50M` LoRA Pure-PyTorch `64x64` Synthetic Suite, Held-Out N = 240)

*Honest scope: All numbers below come from a single frozen CPU run (`209.12s` internal / `217.25s` wall-clock) on our controlled `64x64` RGB synthetic 4-regime diagnostic suite with strictly disjoint 4-way splits (`train=960` seed 101, `cal=240` seed 202, `val=240` seed 303, `test=240` seed 404; split digest `49c6f34785b8bb25`). Model size: `1,471,622` base params -> `1,499,270` total after strict backbone-frozen LoRA (`27,648` trainable, `1.84%`). Verification: `17/17` pytest pass; `DoNotSabotage-v2` PASS (`13` files, `0` findings). These results demonstrate PyTorch VLM training, zero-shortcut evaluation, and decoupled oversight routing—not pretrained multi-billion-parameter natural-image VLM benchmarks.*

| Metric | Raw Softmax | Entropy | Temp-Scaled Softmax (`T=0.9966`) | OversightVLM |
| :--- | :---: | :---: | :---: | :---: |
| Error-Detection AUROC (higher is better) | **`0.8321`** | `0.8312` | **`0.8321`** | `0.8302` |
| Expected Calibration Error / ECE (lower is better) | **`0.0403`** | N/A | `0.0405` | `0.0671` |
| Selective Risk AURC (lower is better) | `0.1559` | N/A | `0.1559` | **`0.1548`** |
| Val-Selected Headroom Safety (higher is better) | `0.7235` (`r*_val=52%`) | N/A | `0.7235` (`r*_val=52%`) | **`0.7300`** (`r*_val=56%`) |
| MM-UPD Dual Accuracy (Clean + IVQD Abstention) | `0.7750` | N/A | `0.7750` | **`0.7917`** |

### Honest Key Findings

- **Paired Bootstrap 95% CIs (`B=1000`, `seed=42`, `N=240`):** `0` lies inside the 95% CI for all 4 scalar deltas comparing `OversightVLM` against both `Raw Softmax` and `Temp-Scaled Softmax` (AUROC `-0.0019` `[-0.0275, +0.0205]`, ECE `+0.0268` `[-0.0073, +0.0794]`, AURC `-0.0010` `[-0.0106, +0.0101]`, Val-Selected Headroom Safety `+0.0065` `[-0.0144, +0.0314]`). There is no statistically significant scalar advantage on AUROC/ECE/AURC/Headroom, and `Raw Softmax` achieves lower point-estimate ECE (`0.0403` vs `0.0671`).
- **Orthogonal AgentX Routing Capability (What Scalar Softmax Lacks):** `OversightVLM`'s practical contribution is decoupled failure-mode detection—`0.9842` visual-degradation AUROC (`p_visual_reliable`), `0.9861` unsolvable IVQD AUROC across all regimes (`p_answerable`), and `0.9875` clean-vs-IVQD AUROC—enabling 4-way AgentX routing (`AUTO_ACT: 73`, `ESCALATE_TO_HUMAN: 53`, `REQUEST_BETTER_VIEW: 60`, `ABSTAIN: 54`) instead of a single undifferentiated confidence score.
- **Automated BoW Text-Only Shortcut Audit:** Clean-vs-IVQD text-only BoW achieves `0.5167` AUROC / `0.5167` accuracy (chance), and uniform `hint_prior` text-only BoW achieves `0.4500` overall accuracy (`0.6500` `circle_count`, `0.3500` `tallest_bar`). On `hint_prior`, raw VLM accuracy is `0.571` on incongruent hints vs `0.625` on congruent hints vs `0.683` on clean scenes.
- **Split Conformal LAC (`alpha=0.10`, val-fitted `q_hat=0.7391`):** Achieved `0.9208` empirical test coverage with `1.70` average prediction set size (`0.4125` singleton rate, `0.9126` UAcc).
- **Post-Hoc Diagnostic Headroom Curve (Diagnostic Only — Not Used for Selection):** Sweeping escalation rate from `0%` to `100%` on `test` illustrates the analytical fatigue curve (`0.6333` at `0%` -> `0.7385` post-hoc peak at `32%` -> `0.5601` at `100%`). Primary evaluation uses the frozen val-selected operating point `r*_val` in the table above.

## Real Pretrained HuggingFace VLM Natural-Image Evaluation (`wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M`, CPU)

To evaluate our calibration (`TemperatureScaler`), distribution-free conformal (`SplitConformalLAC`), and 4-way AgentX `Headroom` routing modules on **real natural photographs** beyond the controlled `64x64` synthetic suite, `src/oversight_vlm/evals/natural_vlm_eval.py` runs zero-shot CPU evaluation of the pretrained HuggingFace dual-encoder VLM **`wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M`** (`23,446,017` params, pretrained on YFCC15M) across strictly disjoint `cal=240` / `val=240` / `test=240` splits (`720` distinct real photographs; split digest `df6da83c3cfe6af2`; CPU inference `71.19s`, total wall-clock `421.52s` including HF streaming; saved to `artifacts/natural_vlm_eval.json`):

- **In-Domain (`clean` & `degraded_occluded`):** `timm/oxford-iiit-pet` (`37` fine-grained cat & dog breeds, ~300–500px RGB photographs; `clean` zero-shot accuracy `48.33%`, `degraded_occluded` accuracy `1.67%`, combined answerable accuracy `32.78%`).
- **Out-of-Domain Unanswerable (`unsolvable_ood`):** `AI-Lab-Makerere/beans` (`500x500px` outdoor plant-leaf photographs queried with the 37 pet-breed prompts).

| Metric (Held-Out Natural-Image Test, All Regimes `N=240`) | Raw Softmax | Temp-Scaled Softmax (`T=1.0416`) | Oversight Probe (`cal`-fitted) |
| :--- | :---: | :---: | :---: |
| Error-Detection AUROC (higher is better) | `0.8095` | `0.8078` | **`0.8950`** (`+0.0872` vs Temp, 95% CI `[+0.0449, +0.1328]`) |
| Expected Calibration Error / ECE (lower is better) | `0.0638` | **`0.0470`** | `0.0609` (answerable-only ECE: **`0.0709`** vs `0.1125` raw) |
| Selective Risk AURC (lower is better) | `0.5809` | `0.5802` | **`0.5357`** (`-0.0444` vs Temp, 95% CI `[-0.0710, -0.0157]`) |
| Val-Selected Unrouted Headroom Safety (`r*_val=88%`) | `0.5884` | `0.5884` | `0.5884` |

### Honest Strengths & Failure Modes (Natural-Image Eval)

- **Statistically Significant Error-Detection & Selective-Risk Gains (`B=1000`, `seed=42`):** On all-regime natural images (`N=240`), the `cal`-fitted decoupled oversight probe beats both `Raw Softmax` and `Temp-Scaled Softmax` with `0` outside the 95% paired bootstrap CI on AUROC (`+0.0855` / `+0.0872`) and AURC (`-0.0452` / `-0.0444`).
- **4-Way AgentX Routing Under 22% Human Capacity (`val`-tuned thresholds):** Routes `N=240` held-out photos into `AUTO_ACT: 67` (all `clean`, boosting autonomous accuracy from `48.33%` clean / `24.58%` forced to **`62.69%`**), `ESCALATE_TO_HUMAN: 53` (`22.08%`, matching capacity), `REQUEST_BETTER_VIEW: 58` (`96.67%` recall on `degraded_occluded`), and `ABSTAIN: 62` (`100.0%` recall on `unsolvable_ood`, plus `2` degraded photos).
- **Honest Failure Modes & Scope Limits:**
  - *Conformal set size & conditional shift:* `SplitConformalLAC` (`alpha=0.10`, `q_hat_cal=0.9925` temp-scaled) satisfies its finite-sample marginal guarantee (**`91.11%`** coverage on `N=180` answerable test), but compact 23.45M TinyCLIP on 37 fine-grained breeds requires wide prediction sets (`20.58` avg classes, `0.0%` singletons, `UAcc=0.0969`) and exhibits conditional under-coverage under degradation (`96.67%` on `clean` vs `80.00%` on `degraded_occluded`).
  - *Unrouted Headroom saturation:* Without 4-way `ABSTAIN`/`REQUEST_BETTER_VIEW` pre-filtering, low forced accuracy (`24.58%`) causes `select_headroom_rate_on_val` to select `r*_val=88%` across all 3 methods, illustrating why decoupled gating is needed to stay within human capacity.
  - *Scope:* CPU zero-shot dual-encoder inference (closed-set 37-breed prompts, synthetic photographic blur/exposure/occlusion on real photos, cross-domain plant-leaf OOD, and analytical Headroom fatigue parameters) — not multi-billion-parameter generative VQA pretraining or human-subject trials.

```bash
# Re-run the pretrained HuggingFace VLM natural-image evaluation on CPU (requires optional `hf` + `datasets` deps in local .venv)
.venv/Scripts/python.exe -m oversight_vlm.evals.natural_vlm_eval
```
