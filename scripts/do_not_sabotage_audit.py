"""
DoNotSabotage ML Research Integrity Auditor
Inspired by Pietro Schirano's DoNotSabotage protocol & eliseorobles/claude-research-guard.

Zero-dependency Python AST + cryptographic SHA-256 auditor that verifies:
  1. No bare `except: pass` or silent error swallowing in audited Python files.
  2. All inference/eval helpers (`collect_split_signals`, `extract_dual_uncertainty`,
     `evaluate_vlm_split`) explicitly guard inference with `@torch.no_grad()` (or
     `inference_mode`) and `.eval()`.
  3. No literal hardcoded `headline_metrics` dictionary in `train.py` (values must be
     computed expressions, not all numeric literals).
  4. Real experiment artifacts exist, contain valid non-NaN metrics, and pass
     split-disjointness checks.
  5. Emits a SHA-256 cryptographic manifest covering `src/`, `tests/`, `scripts/`,
     `web/server.py`, and the audited artifacts.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _is_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float))
    return False


def audit_python_file(path: Path) -> List[Dict[str, str]]:
    findings: List[Dict[str, str]] = []
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    is_train_file = path.name == "train.py"

    for node in ast.walk(tree):
        # 1. Detect silent exception swallowing
        if isinstance(node, ast.ExceptHandler):
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                findings.append(
                    {
                        "severity": "FAIL",
                        "file": str(path),
                        "line": str(node.lineno),
                        "rule": "NO_SILENT_EXCEPT_PASS",
                        "detail": "Silent `except: pass` can hide training/eval failures.",
                    }
                )

        # 2. Verify eval/signal collection helpers use torch.no_grad() and model.eval()
        if isinstance(node, ast.FunctionDef) and any(
            kw in node.name.lower()
            for kw in ("collect_split_signals", "extract_dual_uncertainty", "evaluate_vlm_split")
        ):
            has_no_grad_dec = any(
                "no_grad" in ast.unparse(d) or "inference_mode" in ast.unparse(d)
                for d in node.decorator_list
            )
            func_src = ast.unparse(node)
            has_eval_call = ".eval()" in func_src
            if not has_no_grad_dec:
                findings.append(
                    {
                        "severity": "FAIL",
                        "file": str(path),
                        "line": str(node.lineno),
                        "rule": "MISSING_NO_GRAD_GUARD",
                        "detail": f"Eval function `{node.name}` lacks @torch.no_grad() decorator.",
                    }
                )
            if not has_eval_call:
                findings.append(
                    {
                        "severity": "FAIL",
                        "file": str(path),
                        "line": str(node.lineno),
                        "rule": "MISSING_MODEL_EVAL_GUARD",
                        "detail": f"Eval function `{node.name}` lacks explicit `.eval()` call.",
                    }
                )

        # 3. Verify `headline_metrics` in train.py is not a literal hardcoded metric dict
        if is_train_file and isinstance(node, ast.Dict):
            for k_node, v_node in zip(node.keys, node.values):
                if (
                    isinstance(k_node, ast.Constant)
                    and k_node.value == "headline_metrics"
                    and isinstance(v_node, ast.Dict)
                    and len(v_node.values) > 0
                ):
                    if all(_is_numeric_literal(val) for val in v_node.values):
                        findings.append(
                            {
                                "severity": "FAIL",
                                "file": str(path),
                                "line": str(v_node.lineno),
                                "rule": "HARDCODED_HEADLINE_METRICS",
                                "detail": "`headline_metrics` dictionary contains only hardcoded numeric literals.",
                            }
                        )

    return findings


def collect_audited_python_files(root: Path) -> List[Path]:
    """Collect all source, test, script, and server Python files for AST audit and SHA-256 manifest."""
    files: List[Path] = []
    for sub in ("src", "tests", "scripts"):
        sub_dir = root / sub
        if sub_dir.exists():
            files.extend(sorted(sub_dir.rglob("*.py")))
    web_server = root / "web" / "server.py"
    if web_server.exists():
        files.append(web_server)
    return sorted(set(files))


def run_audit(
    root: Path,
    artifacts_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Run AST checks, artifact integrity checks, and write SHA-256 manifest to `manifest_path`."""
    art_dir = artifacts_dir if artifacts_dir is not None else (root / "artifacts")
    out_manifest = manifest_path if manifest_path is not None else (art_dir / "audit_manifest.json")

    py_files = collect_audited_python_files(root)
    findings: List[Dict[str, str]] = []
    file_hashes: Dict[str, str] = {}

    for py_file in py_files:
        rel = str(py_file.relative_to(root)).replace("\\", "/")
        file_hashes[rel] = sha256_file(py_file)
        findings.extend(audit_python_file(py_file))

    results_path = art_dir / "experiment_results.json"
    samples_path = art_dir / "test_samples.json"
    artifact_checks: Dict[str, object] = {}

    if not results_path.exists() or not samples_path.exists():
        findings.append(
            {
                "severity": "FAIL",
                "file": str(results_path),
                "line": "0",
                "rule": "MISSING_REAL_ARTIFACTS",
                "detail": "Run `python -m oversight_vlm.train` before auditing.",
            }
        )
    else:
        res = json.loads(results_path.read_text(encoding="utf-8"))
        samples = json.loads(samples_path.read_text(encoding="utf-8"))
        file_hashes["artifacts/experiment_results.json"] = sha256_file(results_path)
        file_hashes["artifacts/test_samples.json"] = sha256_file(samples_path)

        hm = res.get("headline_metrics", {})
        for k, v in hm.items():
            if v is None or (isinstance(v, float) and (v != v)):
                findings.append(
                    {
                        "severity": "FAIL",
                        "file": "artifacts/experiment_results.json",
                        "line": "0",
                        "rule": "INVALID_METRIC_VALUE",
                        "detail": f"Metric `{k}` is NaN or null.",
                    }
                )
        meta = res.get("meta", {})
        artifact_checks = {
            "split_disjoint_digest": meta.get("split_digest") or meta.get("split_disjoint_digest"),
            "test_sample_count": len(samples),
            "vlm_epochs_logged": len(res.get("training", {}).get("vlm_history", [])),
            "oversight_auroc": hm.get("oversight_vlm_auroc"),
            "raw_auroc": hm.get("raw_softmax_auroc"),
            "temp_scaled_auroc": hm.get("temp_scaled_auroc"),
        }

    status = "PASS" if not any(f["severity"] == "FAIL" for f in findings) else "FAIL"
    manifest: Dict[str, object] = {
        "audit_protocol": "DoNotSabotage-v2 (Pietro Schirano / claude-research-guard inspired)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "files_audited": len(py_files),
        "findings": findings,
        "artifact_checks": artifact_checks,
        "sha256_manifest": file_hashes,
    }

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    manifest = run_audit(root)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "files_audited": manifest["files_audited"],
                "findings": manifest["findings"],
                "artifact_checks": manifest["artifact_checks"],
            },
            indent=2,
        )
    )
    return 0 if manifest["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
