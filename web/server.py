"""FastAPI server for the OversightVLM AgentX & Research Hub Dashboard."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from oversight_vlm.oversight.headroom_router import HeadroomConfig, sweep_headroom_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REVIEWS_PATH = ARTIFACTS_DIR / "review_notes.jsonl"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="OversightVLM — AgentX Human Oversight Dashboard")
# Configurable state paths (Amendment A3: allows isolated tmp_path testing without mutating artifacts/)
app.state.artifacts_dir = ARTIFACTS_DIR
app.state.reviews_path = REVIEWS_PATH

if (ARTIFACTS_DIR / "test_images").exists():
    app.mount("/images", StaticFiles(directory=str(ARTIFACTS_DIR / "test_images")), name="images")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ReviewNoteIn(BaseModel):
    sample_id: str = Field(..., min_length=1, max_length=128)
    note: str = Field(..., min_length=1, max_length=1000)
    verdict: str = Field("noted", min_length=1, max_length=64)


def _get_artifacts_dir() -> Path:
    return Path(getattr(app.state, "artifacts_dir", ARTIFACTS_DIR))


def _get_reviews_path() -> Path:
    return Path(getattr(app.state, "reviews_path", REVIEWS_PATH))


def _load_json(path: Path) -> object:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Missing artifact: {path.name}. Run training first.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/results")
def get_results() -> Dict[str, object]:
    art_dir = _get_artifacts_dir()
    res = _load_json(art_dir / "experiment_results.json")
    audit_path = art_dir / "audit_manifest.json"
    audit = _load_json(audit_path) if audit_path.exists() else None
    return {"results": res, "audit": audit}


@app.get("/api/samples")
def get_samples(
    decision: str = Query("ALL"),
    regime: str = Query("ALL"),
    limit: int = Query(60, ge=1, le=240),
) -> Dict[str, object]:
    art_dir = _get_artifacts_dir()
    samples: List[Dict[str, object]] = _load_json(art_dir / "test_samples.json")  # type: ignore[assignment]
    filtered = [
        s
        for s in samples
        if (decision == "ALL" or s["decision"] == decision)
        and (regime == "ALL" or s["regime"] == regime)
    ]
    return {"total": len(filtered), "samples": filtered[:limit], "all_count": len(samples)}


@app.get("/api/headroom")
def get_headroom_sweep(
    capacity: float = Query(0.22, ge=0.05, le=0.60),
    base_acc: float = Query(0.93, ge=0.70, le=0.99),
    fatigued_acc: float = Query(0.56, ge=0.40, le=0.80),
) -> Dict[str, object]:
    """Recompute the post-hoc interactive Headroom diagnostic curve on held-out test predictions."""
    art_dir = _get_artifacts_dir()
    samples: List[Dict[str, object]] = _load_json(art_dir / "test_samples.json")  # type: ignore[assignment]
    p_correct = np.array([float(s["p_correct"]) for s in samples])
    max_prob = np.array([float(s["max_prob"]) for s in samples])
    is_correct = np.array([1.0 if s["is_correct"] else 0.0 for s in samples])

    cfg = HeadroomConfig(
        human_capacity=capacity,
        human_base_accuracy=base_acc,
        human_fatigued_accuracy=fatigued_acc,
    )
    payload: Dict[str, object] = {
        "capacity": capacity,
        "diagnostic_note": "Post-hoc interactive diagnostic curve on test (not used for threshold selection)",
        "oversight_vlm": sweep_headroom_curve(1.0 - p_correct, is_correct, cfg),
        "raw_softmax": sweep_headroom_curve(1.0 - max_prob, is_correct, cfg),
    }
    if samples and "temp_scaled_max_prob" in samples[0]:
        temp_prob = np.array([float(s["temp_scaled_max_prob"]) for s in samples])
        payload["temp_scaled_softmax"] = sweep_headroom_curve(1.0 - temp_prob, is_correct, cfg)
    return payload


@app.get("/api/reviews")
def get_reviews() -> Dict[str, object]:
    """Read persisted local human triage notes from append-only JSONL (isolated from benchmark artifacts)."""
    reviews_path = _get_reviews_path()
    if not reviews_path.exists():
        return {"count": 0, "reviews": []}
    records: List[Dict[str, object]] = []
    for line in reviews_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return {"count": len(records), "reviews": records}


@app.post("/api/reviews")
def post_review(payload: ReviewNoteIn) -> Dict[str, object]:
    """Append a local human triage note to review_notes.jsonl without modifying frozen benchmark artifacts."""
    reviews_path = _get_reviews_path()
    reviews_path.parent.mkdir(parents=True, exist_ok=True)
    record: Dict[str, object] = {
        "sample_id": payload.sample_id,
        "note": payload.note.strip(),
        "verdict": payload.verdict.strip(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    with reviews_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return {"status": "saved", "review": record}
