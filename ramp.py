"""Prepare compact RaMP annotations for m/z ranges used during training."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from ramp_db import RampDB

@dataclass
class RampRangeQueryConfig:
    mode: str = "negative"
    ppm: float = 20.0
    adducts: str = "[M-H]-"
    topk: int = 8
    keep_lipid_like_only: bool = True
    min_total_score: float = 0.0
    min_lipid_score: float = 0.0
    include_nonlipid_if_empty: bool = True


def _is_lipid_like_label(s: str) -> bool:
    s = (s or "").lower()
    lipid_markers = [
        "lipid", "fatty acid", "phosph", "ceramide", "sphing",
        "glycer", "cholest", "sterol", "plasmalogen", "acyl",
        "lyso", "cardiolipin", "tg", "dg", "mg", "pc", "pe", "pi",
        "ps", "pg", "pa"
    ]
    return any(m in s for m in lipid_markers)


def _normalize_pathway_name(p: str) -> str:
    return " ".join((p or "").strip().split())


def query_ramp_for_mz_range(
    ramp: RampDB,
    mz_min: float,
    mz_max: float,
    cfg: RampRangeQueryConfig,
) -> Dict[str, Any]:
    """
    Calls your RampDB.mz_range_to_candidates() and returns a compact summary:
    - metabolites: list[{name,rampId,delta,score,lipid_score,classes,db_sources}]
    - pathways: list[{name,count}]
    """

    raw = ramp.mz_range_to_candidates(
        mz_min=mz_min,
        mz_max=mz_max,
        mode=cfg.mode,
        ppm=cfg.ppm,
        adducts=cfg.adducts,
        topk=max(cfg.topk, 1),
        keep_lipid_like_only=cfg.keep_lipid_like_only,
        min_total_score=cfg.min_total_score,
        min_lipid_score=cfg.min_lipid_score,
        include_nonlipid_if_empty=cfg.include_nonlipid_if_empty,
    )

    mets_in: List[Dict[str, Any]] = raw.get("candidates", []) or []
    pathways_counter: Dict[str, int] = {}

    metabolites: List[Dict[str, Any]] = []
    for m in mets_in:
        name = str(m.get("name", "") or "")
        rampId = str(m.get("rampId", "") or "")
        delta = float(m.get("delta", 0.0) or 0.0)
        score = float(m.get("score", 0.0) or 0.0)
        lipid_score = float(m.get("lipid_score", 0.0) or 0.0)

        classes = m.get("classes", []) or []
        db_sources = m.get("db_sources", []) or []
        pws = m.get("pathways", []) or []
        if cfg.keep_lipid_like_only:
            lipidish = False
            for c in classes:
                if _is_lipid_like_label(str(c)):
                    lipidish = True
                    break
            if not lipidish and _is_lipid_like_label(name):
                lipidish = True
            if not lipidish and (lipid_score <= 0.0):
                pass

        metabolites.append(
            {
                "name": name,
                "rampId": rampId,
                "delta": delta,
                "score": score,
                "lipid_score": lipid_score,
                "classes": classes,
                "db_sources": db_sources,
            }
        )

        for p in pws:
            pn = _normalize_pathway_name(str(p))
            if pn:
                pathways_counter[pn] = pathways_counter.get(pn, 0) + 1
    pathways = sorted(
        [{"name": k, "count": v} for k, v in pathways_counter.items()],
        key=lambda x: (-x["count"], x["name"]),
    )

    out = {
        "mz_min": float(mz_min),
        "mz_max": float(mz_max),
        "mode": cfg.mode,
        "ppm": float(cfg.ppm),
        "adducts": cfg.adducts,
        "metabolites": metabolites[: cfg.topk],
        "pathways": pathways[: max(10, cfg.topk)],
        "n_candidates_raw": int(raw.get("n_candidates_raw", 0) or 0),
        "n_candidates_kept": int(raw.get("n_candidates_kept", 0) or 0),
        "notes": raw.get("notes", ""),
    }
    return out


def build_ramp(
    db_path: str,
) -> RampDB:
    if not db_path:
        raise ValueError("RaMP db_path is empty. Provide --ramp_db_path.")
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"RaMP sqlite file not found: {db_path}")
    return RampDB(db_path=db_path)
