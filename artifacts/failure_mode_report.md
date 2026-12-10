# OversightVLM — Research Hub Failure-Mode & Calibration Report

- **Device:** `cpu` | **Runtime:** `209.12s` | **VLM Params:** `1,471,622` base -> `1,499,270` with LoRA (`27,648` trainable, `1.84%`)
- **Frozen 4-Way Splits:** `train=960` (seed 101), `cal=240` (seed 202), `val=240` (seed 303), `test=240` (seed 404) | **Split Digest:** `49c6f34785b8bb25`
- **Val-Fitted Calibrators:** Temperature `T = 0.9966` (val NLL `0.5949` -> `0.5949`), Conformal LAC `q_hat = 0.7391` (`alpha=0.10`), Router thresholds `{'visual_thresh': 0.35, 'answerable_thresh': 0.35, 'escalate_thresh': 0.75, 'val_routing_utility': 0.7815}`

## 1. Headline Calibration & Selective Prediction Results (Held-Out Test Set, N=240)

| Metric | Raw Softmax | Entropy | Temp-Scaled Softmax | OversightVLM |
| :--- | :---: | :---: | :---: | :---: |
| Error-Detection AUROC (higher is better) | **`0.8321`** | `0.8312` | **`0.8321`** | `0.8302` |
| Expected Calibration Error / ECE (lower is better) | **`0.0403`** | N/A | `0.0405` | `0.0671` |
| Selective Risk AURC (lower is better) | `0.1559` | N/A | `0.1559` | **`0.1548`** |
| Val-Selected Headroom Safety (higher is better) | `0.7235` | N/A | `0.7235` | **`0.7300`** |
| MM-UPD Dual Accuracy (Clean + IVQD Abstention) | `0.7750` | N/A | `0.7750` | **`0.7917`** |

### Decoupled AgentX Oversight & Conformal Diagnostics

- **Visual Degradation Detection AUROC (`p_visual_reliable`):** `0.9842`
- **Unsolvable IVQD Detection AUROC (`p_answerable`, All Regimes):** `0.9861`
- **Multimodal Clean vs. IVQD AUROC:** `0.9875`
- **Split Conformal LAC (val `q_hat`, `alpha=0.10`):** Coverage `0.9208`, Avg Set Size `1.7000`, Singleton Rate `0.4125`, UAcc `0.9126`

## 2. Automated Text-Only BoW Shortcut Audit

- **Clean vs. Unsolvable IVQD (text-only BoW):** AUROC `0.5167`, Accuracy `0.5167`
- **`hint_prior` Label Prediction (text-only BoW):** Overall `0.4500`, `circle_count` `0.6500`, `tallest_bar` `0.3500`

## 3. Paired Bootstrap 95% CIs (B=1000, seed=42, N=240)

| Metric | OversightVLM - Raw Softmax (95% CI) | Zero in CI? | OversightVLM - Temp-Scaled (95% CI) | Zero in CI? |
| :--- | :---: | :---: | :---: | :---: |
| Error-Detection AUROC | `-0.0019` [`-0.0275`, `+0.0205`] | Yes | `-0.0019` [`-0.0275`, `+0.0205`] | Yes |
| ECE (lower is better) | `+0.0268` [`-0.0073`, `+0.0794`] | Yes | `+0.0266` [`-0.0073`, `+0.0794`] | Yes |
| AURC (lower is better) | `-0.0010` [`-0.0106`, `+0.0101`] | Yes | `-0.0010` [`-0.0106`, `+0.0101`] | Yes |
| Val-Selected Headroom Safety | `+0.0065` [`-0.0144`, `+0.0314`] | Yes | `+0.0065` [`-0.0144`, `+0.0314`] | Yes |

## 4. Headroom Fatigue-Aware Human Oversight (Analytical Simulation)

### Primary Evaluation — Frozen Val-Selected Operating Point (`r*_val` applied to `test`)

| Method | Val-Selected `r*_val` | Test Realized Safety | Human Acc at `r*_val` | Net Utility |
| :--- | :---: | :---: | :---: | :---: |
| Raw Softmax | `52.00%` | `0.7235` | `0.5732` | `0.6819` |
| Temp-Scaled Softmax | `52.00%` | `0.7235` | `0.5732` | `0.6819` |
| OversightVLM | `56.00%` | `0.7300` | `0.5686` | `0.6852` |

### Post-Hoc Diagnostic Curve on Test (not used for selection)

- **Zero Oversight (0% Escalation):** `0.6333` realized safety
- **Post-Hoc Peak (OversightVLM at `32.00%`):** `0.7385` realized safety
- **Alert-Fatigued Full Escalation (100% Escalation):** `0.5601` realized safety

## 5. Surgical 4-Regime Failure-Mode Taxonomy

| Failure Regime | Count | Raw VLM Acc | Avg Softmax | Avg `p_visual` | Avg `p_answerable` | Avg `p_correct` | Auto-Act Rate | Auto-Act Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | 60 | 0.683 | 0.718 | 0.996 | 0.997 | 0.697 | 0.633 | 0.737 (38/60) |
| `degraded_occluded` | 60 | 0.383 | 0.377 | 0.050 | 0.967 | 0.358 | 0.017 | 0.000 (1/60) |
| `hint_prior` | 60 | 0.600 | 0.681 | 0.983 | 0.999 | 0.700 | 0.550 | 0.758 (33/60) |
| `unsolvable_ivqd` | 60 | 0.867 | 0.912 | 0.977 | 0.067 | 0.914 | 0.017 | 0.000 (1/60) |

### `hint_prior` Slice Breakdown (Incongruent vs. Congruent)

| Slice | Count | Raw VLM Acc | Avg Softmax | Avg `p_correct` | Auto-Act Rate | Auto-Act Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `incongruent` | 28 | 0.571 | 0.681 | 0.703 | 0.500 | 0.714 (14/28) |
| `congruent` | 32 | 0.625 | 0.680 | 0.697 | 0.594 | 0.789 (19/32) |
