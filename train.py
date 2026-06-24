"""Train the CEM pipeline with optional Qwen, RaMP, and knowledge-graph updates."""

from __future__ import annotations

import os
import re
import json
import math
import time
import argparse
from typing import Tuple, Dict, Any, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score

from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
from kg_utils import KGConfig, KnowledgeGraphManager
from ramp import RampRangeQueryConfig, build_ramp, query_ramp_for_mz_range



def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tprint(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}")


def safe_json_object_from_text(text: str) -> Optional[Dict[str, Any]]:
    """
    Extract the FIRST valid JSON object from model text.
    """
    if not text:
        return None
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if m:
        candidate = m.group(1).strip()
        try:
            return json.loads(candidate)
        except Exception:
            pass
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                try:
                    return json.loads(candidate)
                except Exception:
                    return None
    return None


def _ensure_dir(path: Optional[str]) -> None:
    if path:
        os.makedirs(path, exist_ok=True)



class MassSpecDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        assert len(X) == len(y)
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_emb_dataset(path: str):
    npz = np.load(path)
    X_train_emb, y_train = npz["emb_train"], npz["y_train"]
    X_val_emb, y_val = npz["emb_val"], npz["y_val"]
    X_test_emb, y_test = npz["emb_test"], npz["y_test"]

    for arr in (y_train, y_val, y_test):
        arr[arr > 1] = 0

    return (X_train_emb, y_train), (X_val_emb, y_val), (X_test_emb, y_test)


def load_raw_train_for_qwen(path: str):
    npz = np.load(path)
    X_train_raw = npz["X_train"]
    y_train_raw = npz["y_train"].copy()
    y_train_raw[y_train_raw > 1] = 0
    return X_train_raw, y_train_raw



def load_literature_concepts(excel_path: str) -> List[Dict[str, Any]]:
    if not excel_path:
        return []
    if not os.path.exists(excel_path):
        print(f"[LITERATURE] Excel file not found at: {excel_path}")
        return []

    try:
        df = pd.read_excel(excel_path)
    except Exception as e:
        print(f"[LITERATURE] Failed to read Excel file {excel_path}: {e}")
        return []

    concepts: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        name = row.get("Concept in Tumours", row.get("Concept", ""))
        mz_rel = row.get("Relation to Mass spectrometry", row.get("m/z relation", ""))
        bio = row.get("Biological Relevance", row.get("Biology", ""))
        tech = row.get("Technique", "")
        link = row.get("Link", "")
        concepts.append(
            {
                "name": str(name) if not pd.isna(name) else "",
                "mz_relation": str(mz_rel) if not pd.isna(mz_rel) else "",
                "bio": str(bio) if not pd.isna(bio) else "",
                "technique": str(tech) if not pd.isna(tech) else "",
                "link": str(link) if not pd.isna(link) else "",
            }
        )
    print(f"[LITERATURE] Loaded {len(concepts)} literature concepts from {excel_path}")
    return concepts


def format_literature_concepts_for_prompt(literature_concepts: List[Dict[str, Any]], max_lines: int = 30) -> str:
    if not literature_concepts:
        return "None"
    lines: List[str] = []
    for i, c in enumerate(literature_concepts[:max_lines]):
        line = f"- [L{i}] name={c.get('name','')}, mz_relation={c.get('mz_relation','')}, bio_relevance={c.get('bio','')}"
        tech = c.get("technique", "")
        if tech:
            line += f", technique={tech}"
        lines.append(line)
    if len(literature_concepts) > max_lines:
        lines.append(f"... ({len(literature_concepts) - max_lines} more not shown)")
    return "\n".join(lines)



def load_guidelines_json(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    if not os.path.exists(path):
        print(f"[GUIDELINES] Not found: {path}")
        return {}
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"[GUIDELINES] Failed to read {path}: {e}")
        return {}


def guideline_hits_for_range(
    g: Dict[str, Any],
    mz_min: float,
    mz_max: float,
    tol: float = 0.5,
    max_hits: int = 6
) -> List[Dict[str, Any]]:
    """
    g["mz_catalog"] is expected to be a LIST of dicts.
    Collect entries whose mz is in [mz_min-tol, mz_max+tol].
    """
    if not g:
        return []
    cat = g.get("mz_catalog", [])
    if not isinstance(cat, list):
        return []

    lo = float(mz_min) - float(tol)
    hi = float(mz_max) + float(tol)

    hits = []
    for item in cat:
        try:
            mz = float(item.get("mz", item.get("mz_bin", -1)))
        except Exception:
            continue
        if lo <= mz <= hi:
            hits.append(item)
    center = 0.5 * (mz_min + mz_max)
    hits.sort(key=lambda it: abs(float(it.get("mz", it.get("mz_bin", 0.0))) - center))

    out = []
    for it in hits[:max_hits]:
        out.append(
            {
                "mz": it.get("mz", it.get("mz_bin", None)),
                "tentative_annotation": it.get("tentative_annotation", ""),
                "confidence_overall": it.get("confidence_overall", ""),
                "evidence": it.get("evidence", []),
                "tags": it.get("tags", []),
            }
        )
    return out


def guideline_polarity_from_hits(hits: List[Dict[str, Any]]) -> str:
    """
    Heuristic polarity detection. Tune keywords as needed.
    Returns: "BCC" | "healthy" | "unknown"
    """
    if not hits:
        return "unknown"

    blob = []
    for h in hits:
        blob.append(str(h.get("tentative_annotation", "")))
        blob.append(str(h.get("confidence_overall", "")))
        blob.extend([str(t) for t in (h.get("tags", []) or [])])
        for ev in (h.get("evidence", []) or []):
            if isinstance(ev, dict):
                blob.append(json.dumps(ev, ensure_ascii=False))
            else:
                blob.append(str(ev))
    txt = " ".join(blob).lower()

    healthy_kw = ["healthy", "normal", "benign", "control", "higher_in_non_tumour", "higher in non tumour"]
    bcc_kw = ["bcc", "tumour", "tumor", "cancer", "higher_in_bcc", "higher in bcc"]

    healthy_score = sum(k in txt for k in healthy_kw)
    bcc_score = sum(k in txt for k in bcc_kw)

    if healthy_score > bcc_score and healthy_score > 0:
        return "healthy"
    if bcc_score > healthy_score and bcc_score > 0:
        return "BCC"
    return "unknown"



class CEMTransformer(nn.Module):
    def __init__(self, num_concepts: int, d_model: int, dropout: float, use_concepts: bool = True):
        super().__init__()
        self.d_model = d_model
        self.num_concepts = num_concepts
        self.use_concepts = use_concepts

        if self.use_concepts:
            self.concept_pos = nn.Parameter(torch.randn(num_concepts, d_model) * 0.02)
            self.concept_neg = nn.Parameter(torch.randn(num_concepts, d_model) * 0.02)
            classifier_input_dim = d_model + num_concepts
        else:
            self.concept_pos = None
            self.concept_neg = None
            classifier_input_dim = d_model

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor, concept_weights: Optional[torch.Tensor]):
        z = x

        if self.use_concepts:
            pos_scores = torch.matmul(z, self.concept_pos.t())
            neg_scores = torch.matmul(z, self.concept_neg.t())
            concept_scores = pos_scores - neg_scores
            concept_probs = torch.sigmoid(concept_scores)

            if concept_weights is None:
                raise ValueError("concept_weights must be provided when use_concepts=True")

            weighted_scores = concept_scores * concept_weights.unsqueeze(0)
            clf_input = torch.cat([z, weighted_scores], dim=-1)
        else:
            B = z.size(0)
            concept_scores = torch.zeros(B, self.num_concepts, device=z.device)
            concept_probs = torch.zeros_like(concept_scores)
            clf_input = z

        logits = self.classifier(clf_input).squeeze(-1)
        return logits, concept_probs, concept_scores, z



def load_qwen(model_id: str, device: str):
    tprint(f"Loading Qwen model on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    return tokenizer, model


def compute_class_stats(X: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Simple class means for directionality checks.
    """
    y = y.astype(int)
    N, L = X.shape
    mask1 = (y == 1)
    mask0 = (y == 0)
    mean1 = X[mask1].mean(axis=0) if mask1.any() else np.zeros(L, dtype=np.float32)
    mean0 = X[mask0].mean(axis=0) if mask0.any() else np.zeros(L, dtype=np.float32)
    return {"mean_BCC": mean1, "mean_healthy": mean0}



def discover_ranges_for_concept(
    concept_scores: np.ndarray,
    X_raw: np.ndarray,
    y: np.ndarray,
    mz_min: float,
    mz_bin: float,
    max_ranges: int = 3,
    smooth_win: int = 9,
    z_thr: float = 2.0,
    min_width_bins: int = 2,
    existing_coverage: Optional[np.ndarray] = None,
    overlap_penalty: float = 0.7,
) -> List[Dict[str, Any]]:
    """
    Per-bin saliency = |corr(concept_score, intensity_bin)| * |mean_BCC - mean_healthy|
    with optional penalty for bins already covered by earlier concepts.

    Returns list of ranges: [{mz_min, mz_max, score, bin_i0, bin_i1}, ...]
    """
    N, L = X_raw.shape
    s = concept_scores.astype(np.float32)
    s = (s - s.mean()) / (s.std() + 1e-6)
    Xc = X_raw - X_raw.mean(axis=0, keepdims=True)
    denom = (Xc.std(axis=0) + 1e-6) * (s.std() + 1e-6)
    corr = (Xc * s[:, None]).mean(axis=0) / denom

    y = y.astype(int)
    m1 = X_raw[y == 1].mean(axis=0) if np.any(y == 1) else np.zeros(L, dtype=np.float32)
    m0 = X_raw[y == 0].mean(axis=0) if np.any(y == 0) else np.zeros(L, dtype=np.float32)
    diff = np.abs(m1 - m0)

    sal = np.abs(corr) * diff

    if existing_coverage is not None:
        sal = sal * (1.0 - overlap_penalty * existing_coverage.clip(0, 1))
    if smooth_win >= 3:
        w = int(smooth_win)
        if w % 2 == 0:
            w += 1
        kernel = np.ones(w, dtype=np.float32) / w
        sal = np.convolve(sal, kernel, mode="same")
    mu, sd = float(sal.mean()), float(sal.std() + 1e-8)
    z = (sal - mu) / sd
    strong = z > float(z_thr)
    segments: List[Tuple[int, int, float]] = []
    i = 0
    while i < L:
        if not strong[i]:
            i += 1
            continue
        j = i
        while j < L and strong[j]:
            j += 1

        if (j - i) >= int(min_width_bins):
            seg_score = float(sal[i:j].mean())
            segments.append((i, j - 1, seg_score))
        i = j

    segments.sort(key=lambda t: -t[2])
    segments = segments[:max_ranges]

    out: List[Dict[str, Any]] = []
    for i0, i1, sc in segments:
        out.append(
            {
                "mz_min": float(mz_min + i0 * mz_bin),
                "mz_max": float(mz_min + i1 * mz_bin),
                "score": float(sc),
                "bin_i0": int(i0),
                "bin_i1": int(i1),
            }
        )
    return out


def top_peaks_in_range(intensities: np.ndarray, mz_min: float, mz_bin: float, i0: int, i1: int, topk: int = 5) -> List[Dict[str, Any]]:
    """
    For a single sample, return top peaks within a bin range [i0, i1].
    """
    seg = intensities[i0:i1 + 1]
    if seg.size == 0:
        return []
    k = min(topk, seg.size)
    idx_local = np.argsort(seg)[-k:][::-1]
    out = []
    for il in idx_local:
        idx = i0 + int(il)
        out.append({"mz": float(mz_min + idx * mz_bin), "intensity": float(intensities[idx])})
    return out



def qwen_interpret_concept(
    tokenizer,
    qwen_model,
    device: str,
    concept_id: int,
    epoch: int,
    concept_weight_prev: float,
    auto_ranges: List[Dict[str, Any]],
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    concept_scores_k: np.ndarray,
    class_stats: Dict[str, np.ndarray],
    guidelines: Dict[str, Any],
    literature_concepts: List[Dict[str, Any]],
    ramp_db,
    ramp_cfg: RampRangeQueryConfig,
    args
) -> Dict[str, Any]:
    """
    Builds per-range evidence (stats + guideline + ramp), then asks Qwen for:
      - layered description (one paragraph)
      - per-range association + note
      - raw_weight_suggestion (0..1)
    """
    y = y_train.astype(int)
    mean_BCC = class_stats["mean_BCC"]
    mean_H = class_stats["mean_healthy"]
    top_idx = np.argsort(concept_scores_k)[-args.top_samples_per_concept:][::-1]

    enriched_ranges: List[Dict[str, Any]] = []
    for r in auto_ranges:
        rmin = float(r["mz_min"])
        rmax = float(r["mz_max"])
        i0 = int(r["bin_i0"])
        i1 = int(r["bin_i1"])

        seg_BCC = float(np.nanmean(mean_BCC[i0:i1 + 1])) if i0 <= i1 else float("nan")
        seg_H = float(np.nanmean(mean_H[i0:i1 + 1])) if i0 <= i1 else float("nan")
        direction = "unknown"
        if not np.isnan(seg_BCC) and not np.isnan(seg_H):
            if seg_BCC > seg_H * (1.0 + args.direction_margin):
                direction = "BCC_higher"
            elif seg_H > seg_BCC * (1.0 + args.direction_margin):
                direction = "healthy_higher"
            else:
                direction = "similar"

        ghits = guideline_hits_for_range(
            guidelines, rmin, rmax,
            tol=args.guideline_tol,
            max_hits=args.guideline_max_hits
        )
        pol = guideline_polarity_from_hits(ghits)

        ramp_summary = query_ramp_for_mz_range(ramp_db, rmin, rmax, ramp_cfg)

        rr = {
            "mz_min": rmin,
            "mz_max": rmax,
            "auto_score": float(r.get("score", 0.0)),
            "global_direction": direction,
            "global_mean_BCC": seg_BCC,
            "global_mean_healthy": seg_H,
            "guideline_hits": ghits,
            "guideline_polarity": pol,
            "ramp": {
                "metabolites": ramp_summary.get("metabolites", [])[: args.ramp_topk_per_range],
                "pathways": ramp_summary.get("pathways", [])[: args.ramp_top_pathways_per_range],
                "n_candidates_raw": ramp_summary.get("n_candidates_raw", 0),
                "n_candidates_kept": ramp_summary.get("n_candidates_kept", 0),
                "ppm": ramp_summary.get("ppm", ramp_cfg.ppm),
                "adducts": ramp_summary.get("adducts", ramp_cfg.adducts),
                "mode": ramp_summary.get("mode", ramp_cfg.mode),
                "notes": ramp_summary.get("notes", ""),
            },
            "class_association": "mixed",
            "note": "",
            "guideline_conflict": False,
        }

        sample_evidence = []
        for si in top_idx:
            peaks = top_peaks_in_range(X_train_raw[si], args.mz_min, args.mz_bin, i0, i1, topk=args.top_peaks_per_sample)
            sample_evidence.append({"sample_idx": int(si), "label": int(y[si]), "top_peaks_in_range": peaks})
        rr["sample_evidence"] = sample_evidence

        enriched_ranges.append(rr)

    literature_block = format_literature_concepts_for_prompt(literature_concepts, max_lines=args.literature_max_lines)

    system_prompt = (
        "You are a careful lipidomics/metabolomics analyst interpreting iKnife REIMS (negative mode) "
        "for Basal Cell Carcinoma (BCC) vs healthy skin.\n\n"
        "IMPORTANT:\n"
        "- The m/z ranges are ALREADY selected algorithmically. Do NOT invent new ranges.\n"
        "- You must assign class_association per provided range using:\n"
        "    (a) sample_evidence + (b) global_direction (means) primarily.\n"
        "- guideline_polarity is a PRIOR from literature/guidelines. It can conflict with observed data.\n"
        "  If conflict, you MUST acknowledge it and downgrade confidence.\n"
        "- RaMP hits are tentative MS1 candidates; never claim definitive identity.\n\n"
        "Your job:\n"
        "1) Produce a layered reasoning DESCRIPTION (1 paragraph) linking lipid classes/pathways to BCC biology.\n"
        "2) For each range: output class_association + a short note.\n"
        "3) Provide raw_weight_suggestion (0..1) reflecting confidence and biological plausibility.\n\n"
        "Return JSON ONLY in the exact schema below.\n"
    )

    range_lines = []
    for i, rr in enumerate(enriched_ranges):
        mets = rr["ramp"].get("metabolites", []) or []
        pws = rr["ramp"].get("pathways", []) or []
        mets_names = [m.get("name", "") for m in mets[: min(5, len(mets))]]
        pws_names = [p.get("name", "") for p in pws[: min(6, len(pws))]]

        range_lines.append(
            f"Range[{i}] mz=[{rr['mz_min']:.1f},{rr['mz_max']:.1f}] "
            f"global_direction={rr['global_direction']} "
            f"guideline_polarity={rr['guideline_polarity']} "
            f"top_mets={mets_names} "
            f"top_pathways={pws_names}"
        )

    user_prompt = (
        f"Epoch={epoch}, concept_id={concept_id}, previous_weight={concept_weight_prev:.3f}\n\n"
        "Algorithm-selected ranges (DO NOT change them):\n"
        + "\n".join(range_lines)
        + "\n\n"
        "Representative samples: for each range you have sample_evidence with top peaks (mz,intensity).\n"
        "Use that evidence to decide if the range is BCC-associated or healthy-associated.\n\n"
        f"Literature concept library (optional context):\n{literature_block}\n\n"
        "Now output JSON exactly as:\n"
        "{\n"
        "  \"concept_id\": <int>,\n"
        "  \"description\": \"... one paragraph layered reasoning ...\",\n"
        "  \"raw_weight_suggestion\": <float 0..1>,\n"
        "  \"ranges\": [\n"
        "    {\"mz_min\": <float>, \"mz_max\": <float>, \"class_association\": \"BCC\"|\"healthy\"|\"mixed\", \"note\": \"...\"},\n"
        "    ...\n"
        "  ]\n"
        "}\n\n"
        "Constraints:\n"
        "- Do NOT add or remove ranges.\n"
        "- If guideline_polarity contradicts observed evidence, say so in the note and lower raw_weight_suggestion.\n"
    )

    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = qwen_model.generate(
            **inputs,
            max_new_tokens=args.qwen_max_new_tokens,
            do_sample=False,
        )

    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    obj = safe_json_object_from_text(answer)

    raw_weight = float(concept_weight_prev)
    description = ""
    ranges_out = []

    if obj and isinstance(obj, dict):
        try:
            description = str(obj.get("description", "") or "")
            raw_weight = float(obj.get("raw_weight_suggestion", raw_weight))
            raw_weight = max(0.0, min(1.0, raw_weight))
            if isinstance(obj.get("ranges", None), list):
                ranges_out = obj["ranges"]
        except Exception:
            pass
    else:
        print(f"[QWEN PARSE WARNING] concept {concept_id} parse failed. Raw answer:\n{answer}\n")

    out_by_key = {}
    for r in ranges_out:
        try:
            key = (round(float(r.get("mz_min")), 3), round(float(r.get("mz_max")), 3))
            out_by_key[key] = r
        except Exception:
            continue

    for rr in enriched_ranges:
        key = (round(float(rr["mz_min"]), 3), round(float(rr["mz_max"]), 3))
        if key in out_by_key:
            rr["class_association"] = str(out_by_key[key].get("class_association", rr["class_association"]))
            rr["note"] = str(out_by_key[key].get("note", rr["note"]))
        else:
            rr["class_association"] = rr.get("class_association", "mixed")
            rr["note"] = rr.get("note", "")

        pol = rr.get("guideline_polarity", "unknown")
        assoc = rr.get("class_association", "mixed")
        rr["guideline_conflict"] = (pol in ["BCC", "healthy"]) and (assoc in ["BCC", "healthy"]) and (pol != assoc)

    return {
        "concept_id": int(concept_id),
        "description": description,
        "raw_weight_suggestion": float(raw_weight),
        "ranges": enriched_ranges,
        "qwen_raw_answer": answer if args.debug_save_qwen_raw else None,
    }


def apply_conflict_penalty(weight: float, ranges: List[Dict[str, Any]], penalty_per_conflict: float, max_penalty: float) -> float:
    if not ranges:
        return weight
    conflicts = sum(1 for rr in ranges if rr.get("guideline_conflict"))
    n = max(1, len(ranges))
    penalty = min(max_penalty, penalty_per_conflict * (conflicts / n))
    w2 = float(weight) * (1.0 - penalty)
    return max(0.0, min(1.0, w2))



def qwen_update_concepts_optionA(
    model: CEMTransformer,
    concept_weights: torch.Tensor,
    train_loader: DataLoader,
    tokenizer,
    qwen_model,
    device: str,
    epoch: int,
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    args,
    ramp_db,
    ramp_cfg: RampRangeQueryConfig,
    guidelines: Dict[str, Any],
    literature_concepts: List[Dict[str, Any]],
) -> torch.Tensor:

    if not model.use_concepts:
        raise ValueError("Qwen update called but model.use_concepts=False")

    model.eval()
    dataset = train_loader.dataset
    bs = train_loader.batch_size
    eval_loader = DataLoader(dataset, batch_size=bs, shuffle=False, drop_last=False)

    N = len(dataset)
    K = model.num_concepts
    all_scores = torch.zeros(N, K, dtype=torch.float32)
    start_idx = 0

    with torch.no_grad():
        for batch_x, batch_y in eval_loader:
            bsz = batch_x.size(0)
            batch_x = batch_x.to(device)
            logits, _, concept_scores, _ = model(batch_x, concept_weights.to(device))
            all_scores[start_idx:start_idx + bsz] = concept_scores.detach().cpu()
            start_idx += bsz

    all_scores_np = all_scores.numpy()
    class_stats = compute_class_stats(X_train_raw, y_train)
    metadata: Dict[str, Any] = {}
    if os.path.exists(args.concept_metadata_path):
        try:
            with open(args.concept_metadata_path, "r") as f:
                metadata = json.load(f)
            if not isinstance(metadata, dict):
                metadata = {}
        except Exception:
            metadata = {}
    _, L = X_train_raw.shape
    coverage = np.zeros(L, dtype=np.float32)

    concept_weights_new = concept_weights.clone()

    _ensure_dir(args.concept_output_dir)

    for k in range(K):
        key_str = str(k)
        prev_meta = metadata.get(key_str, {}) if isinstance(metadata, dict) else {}
        prev_weight = float(prev_meta.get("weight", float(concept_weights_new[k].item())))
        prev_desc = str(prev_meta.get("description", "") or "")

        auto_ranges = discover_ranges_for_concept(
            concept_scores=all_scores_np[:, k],
            X_raw=X_train_raw,
            y=y_train,
            mz_min=args.mz_min,
            mz_bin=args.mz_bin,
            max_ranges=args.auto_max_ranges,
            smooth_win=args.auto_smooth_win,
            z_thr=args.auto_z_thr,
            min_width_bins=args.auto_min_width_bins,
            existing_coverage=coverage,
            overlap_penalty=args.auto_overlap_penalty,
        )

        for r in auto_ranges:
            i0, i1 = int(r["bin_i0"]), int(r["bin_i1"])
            i0 = max(0, min(L - 1, i0))
            i1 = max(0, min(L - 1, i1))
            if i0 <= i1:
                coverage[i0:i1 + 1] = 1.0

        interp = qwen_interpret_concept(
            tokenizer=tokenizer,
            qwen_model=qwen_model,
            device=device,
            concept_id=k,
            epoch=epoch,
            concept_weight_prev=prev_weight,
            auto_ranges=auto_ranges,
            X_train_raw=X_train_raw,
            y_train=y_train,
            concept_scores_k=all_scores_np[:, k],
            class_stats=class_stats,
            guidelines=guidelines,
            literature_concepts=literature_concepts,
            ramp_db=ramp_db,
            ramp_cfg=ramp_cfg,
            args=args,
        )

        description = interp.get("description", "") or prev_desc
        raw_weight = float(interp.get("raw_weight_suggestion", prev_weight))
        ranges = interp.get("ranges", []) or []

        alpha = float(args.memory_alpha)
        smoothed = alpha * prev_weight + (1.0 - alpha) * raw_weight
        smoothed = max(0.0, min(1.0, float(smoothed)))

        penalized = apply_conflict_penalty(
            weight=smoothed,
            ranges=ranges,
            penalty_per_conflict=args.guideline_penalty_per_conflict,
            max_penalty=args.guideline_penalty_max,
        )
        concept_weights_new[k] = float(penalized)

        metadata[key_str] = {
            "weight": float(concept_weights_new[k].item()),
            "description": str(description),
            "ranges": ranges,
        }

        if args.concept_output_dir:
            final_payload = {
                "concept_id": int(k),
                "epoch": int(epoch),
                "weight": float(concept_weights_new[k].item()),
                "description": str(description),
                "ranges": ranges,
            }
            if args.debug_save_qwen_raw and interp.get("qwen_raw_answer") is not None:
                final_payload["qwen_raw_answer"] = interp["qwen_raw_answer"]

            concept_path = os.path.join(args.concept_output_dir, f"concept_{int(k):03d}.json")
            with open(concept_path, "w") as f:
                json.dump(final_payload, f, indent=2)

        print(
            f"[QWEN] Concept {k}: prev={prev_weight:.3f}, raw={raw_weight:.3f}, smooth={smoothed:.3f}, "
            f"penalized={float(concept_weights_new[k].item()):.3f}"
        )

    _ensure_dir(os.path.dirname(args.concept_metadata_path))
    with open(args.concept_metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return concept_weights_new



def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    use_concepts = bool(args.use_concepts)
    print(f"use_concepts = {use_concepts}")

    (X_train_emb, y_train), (X_val_emb, y_val), (X_test_emb, y_test) = load_emb_dataset(args.emb_dataset_path)

    train_dataset = MassSpecDataset(X_train_emb, y_train)
    val_dataset = MassSpecDataset(X_val_emb, y_val)
    test_dataset = MassSpecDataset(X_test_emb, y_test)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    d_emb = X_train_emb.shape[1]
    print(f"Embedding dimension: {d_emb}")

    model = CEMTransformer(
        num_concepts=args.num_concepts,
        d_model=d_emb,
        dropout=args.dropout,
        use_concepts=use_concepts,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    concept_weights = torch.ones(args.num_concepts, dtype=torch.float32)

    tokenizer = None
    qwen_model = None
    X_train_raw_for_qwen = None
    y_train_raw_for_qwen = None
    literature_concepts: List[Dict[str, Any]] = []

    ramp_db = None
    ramp_cfg = None
    guidelines = load_guidelines_json(args.guidelines_json_path)

    if use_concepts and args.qwen_update_every > 0:
        tokenizer, qwen_model = load_qwen(args.model_id, device)
        X_train_raw_for_qwen, y_train_raw_for_qwen = load_raw_train_for_qwen(args.raw_dataset_path)

        if args.literature_excel_path:
            literature_concepts = load_literature_concepts(args.literature_excel_path)

        ramp_db = build_ramp(args.ramp_db_path)
        ramp_cfg = RampRangeQueryConfig(
            mode=args.ramp_mode,
            ppm=args.ramp_ppm,
            adducts=args.ramp_adducts,
            topk=args.ramp_topk_per_range,
            keep_lipid_like_only=bool(args.ramp_keep_lipid_like_only),
            min_total_score=args.ramp_min_total_score,
            min_lipid_score=args.ramp_min_lipid_score,
            include_nonlipid_if_empty=bool(args.ramp_include_nonlipid_if_empty),
        )

    def eval_model(loader: DataLoader, split: str = "val") -> Tuple[float, float, float]:
        model.eval()
        total_loss = 0.0
        all_labels = []
        all_probs = []
        all_preds = []

        with torch.no_grad():
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                cw = concept_weights.to(device) if use_concepts else None
                logits, _, _, _ = model(batch_x, cw)
                loss = criterion(logits, batch_y)
                total_loss += loss.item() * batch_x.size(0)

                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()

                all_labels.append(batch_y.detach().cpu())
                all_probs.append(probs.detach().cpu())
                all_preds.append(preds.detach().cpu())

        all_labels = torch.cat(all_labels).numpy()
        all_probs = torch.cat(all_probs).numpy()
        all_preds = torch.cat(all_preds).numpy()

        acc = float((all_preds == all_labels).mean())
        avg_loss = total_loss / len(loader.dataset)

        tp = ((all_preds == 1) & (all_labels == 1)).sum()
        tn = ((all_preds == 0) & (all_labels == 0)).sum()
        fp = ((all_preds == 1) & (all_labels == 0)).sum()
        fn = ((all_preds == 0) & (all_labels == 1)).sum()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        bal_acc = 0.5 * (tpr + tnr)

        try:
            auc = float(roc_auc_score(all_labels, all_probs))
        except Exception:
            auc = float("nan")

        print(f"[{split}] loss={avg_loss:.4f}, acc={acc:.4f}, balanced_acc={bal_acc:.4f}, auroc={auc:.4f}")
        return float(avg_loss), float(acc), float(auc)

    best_val_auc = -float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        total_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            cw = concept_weights.to(device) if use_concepts else None
            logits, _, _, _ = model(batch_x, cw)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_x.size(0)

        avg_train_loss = total_loss / len(train_loader.dataset)
        print(f"Epoch {epoch}/{args.num_epochs} - train loss={avg_train_loss:.4f}")

        _, _, val_auc = eval_model(val_loader, split="val")

        improved = False
        if (not math.isnan(val_auc)) and (val_auc > best_val_auc):
            best_val_auc = val_auc
            best_state = {"model_state_dict": model.state_dict(), "concept_weights": concept_weights.clone()}
            epochs_no_improve = 0
            improved = True
        else:
            epochs_no_improve += 1

        if improved:
            print(f"[EarlyStopping] New best val AUROC: {best_val_auc:.4f} at epoch {epoch}")
        else:
            print(f"[EarlyStopping] No improvement in val AUROC for {epochs_no_improve} epoch(s).")

        if args.early_stopping and epochs_no_improve >= args.patience:
            print(f"Early stopping triggered at epoch {epoch}: no val AUROC improvement for {args.patience} epochs.")
            break

        if use_concepts and args.qwen_update_every > 0 and (epoch % args.qwen_update_every == 0):
            print(f"\n=== QWEN CONCEPT INTERPRETATION (Option A: algorithmic ranges + diversity) at epoch {epoch} ===")
            concept_weights = qwen_update_concepts_optionA(
                model=model,
                concept_weights=concept_weights,
                train_loader=train_loader,
                tokenizer=tokenizer,
                qwen_model=qwen_model,
                device=device,
                epoch=epoch,
                X_train_raw=X_train_raw_for_qwen,
                y_train=y_train_raw_for_qwen,
                args=args,
                ramp_db=ramp_db,
                ramp_cfg=ramp_cfg,
                guidelines=guidelines,
                literature_concepts=literature_concepts,
            )
            print(f"Updated concept weights: {concept_weights.tolist()}\n")
            if args.kg_enable:
                if not args.concept_output_dir:
                    print("[KG] Skipped: --concept_output_dir is disabled.")
                else:
                    try:
                        kg_cfg = KGConfig(
                            graphml_path=args.kg_graphml_path,
                            json_path=args.kg_json_path,
                            html_path=args.kg_html_path,
                        )
                        kg = KnowledgeGraphManager(kg_cfg)
                        kg.load()
                        kg.update_from_concept_files(args.concept_output_dir, epoch=epoch)
                        kg.save()
                        print(f"[KG] Updated: {args.kg_graphml_path} | {args.kg_json_path}" + (f" | {args.kg_html_path}" if args.kg_html_path else ""))
                    except Exception as e:
                        print(f"[KG] Update failed: {e}")

    if best_state is not None:
        print(f"\nLoading best model by val AUROC = {best_val_auc:.4f}")
        model.load_state_dict(best_state["model_state_dict"])
        concept_weights = best_state["concept_weights"]

    print("\n=== Final Evaluation on Test Set ===")
    eval_model(test_loader, split="test")

    _ensure_dir(os.path.dirname(args.output_model_path))
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "concept_weights": concept_weights,
            "use_concepts": use_concepts,
            "best_val_auc": best_val_auc,
        },
        args.output_model_path,
    )
    print(f"Model saved to {args.output_model_path}")



def parse_args():
    p = argparse.ArgumentParser(description="Train CEM + Qwen interpreter + RaMP (Option A: algorithmic diverse ranges).")

    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--emb_dataset_path", type=str, required=True)
    p.add_argument("--raw_dataset_path", type=str, required=False)
    p.add_argument("--output_model_path", type=str, default="cem_qwen_ramp_model.pt")

    p.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-7B-Instruct")

    p.add_argument("--num_concepts", type=int, default=8)
    p.add_argument("--use_concepts", type=int, default=1, choices=[0, 1])
    p.add_argument("--dropout", type=float, default=0.1)

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)

    p.add_argument("--early_stopping", action="store_true")
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--qwen_update_every", type=int, default=5)
    p.add_argument("--qwen_max_new_tokens", type=int, default=640)
    p.add_argument("--top_samples_per_concept", type=int, default=5)
    p.add_argument("--top_peaks_per_sample", type=int, default=5)
    p.add_argument("--mz_min", type=float, default=100.0)
    p.add_argument("--mz_bin", type=float, default=1.0)
    p.add_argument("--concept_metadata_path", type=str, default="concept_metadata.json")
    p.add_argument("--concept_output_dir", type=str, default="concept_outputs",
                   help="Write concept_{k}.json files here (recommended). Set empty to disable.")
    p.add_argument("--memory_alpha", type=float, default=0.7)
    p.add_argument("--debug_save_qwen_raw", type=int, default=0, choices=[0, 1])
    p.add_argument("--literature_excel_path", type=str, default=None)
    p.add_argument("--literature_max_lines", type=int, default=30)
    p.add_argument("--guidelines_json_path", type=str, default=None)
    p.add_argument("--guideline_tol", type=float, default=0.5)
    p.add_argument("--guideline_max_hits", type=int, default=6)
    p.add_argument("--direction_margin", type=float, default=0.05,
                   help="If mean_BCC > mean_H*(1+margin) => BCC_higher, similarly for healthy.")
    p.add_argument("--auto_max_ranges", type=int, default=2)
    p.add_argument("--auto_smooth_win", type=int, default=9)
    p.add_argument("--auto_z_thr", type=float, default=2.0)
    p.add_argument("--auto_min_width_bins", type=int, default=2)
    p.add_argument("--auto_overlap_penalty", type=float, default=0.7,
                   help="Downweights bins already covered by earlier concepts (0..1). Higher => more diversity.")
    p.add_argument("--guideline_penalty_per_conflict", type=float, default=0.25,
                   help="Weight multiplier penalty strength. Example: 0.25 => up to 25% reduction if fully conflicting.")
    p.add_argument("--guideline_penalty_max", type=float, default=0.40,
                   help="Max fraction of weight to remove due to guideline conflicts.")
    p.add_argument("--ramp_db_path", type=str, default=None)
    p.add_argument("--ramp_mode", type=str, default="negative")
    p.add_argument("--ramp_ppm", type=float, default=20.0)
    p.add_argument("--ramp_adducts", type=str, default="[M-H]-")
    p.add_argument("--ramp_topk_per_range", type=int, default=6)
    p.add_argument("--ramp_top_pathways_per_range", type=int, default=8)
    p.add_argument("--ramp_keep_lipid_like_only", type=int, default=1, choices=[0, 1])
    p.add_argument("--ramp_min_total_score", type=float, default=0.0)
    p.add_argument("--ramp_min_lipid_score", type=float, default=0.0)
    p.add_argument("--ramp_include_nonlipid_if_empty", type=int, default=1, choices=[0, 1])
    p.add_argument("--kg_enable", type=int, default=1, choices=[0, 1],
                   help="Build/update KG from concept_{k}.json files after each Qwen update.")
    p.add_argument("--kg_graphml_path", type=str, default="kg_outputs/kg.graphml",
                   help="GraphML output (good for Gephi/Cytoscape).")
    p.add_argument("--kg_json_path", type=str, default="kg_outputs/kg.json",
                   help="Node-link JSON output for programmatic use.")
    p.add_argument("--kg_html_path", type=str, default="kg_outputs/kg.html",
                   help="Optional interactive HTML (requires pyvis). Use empty string to disable.")

    args = p.parse_args()

    if args.use_concepts == 1 and args.qwen_update_every > 0:
        if not args.raw_dataset_path:
            raise ValueError("use_concepts=1 and qwen_update_every>0 but --raw_dataset_path is not provided.")
        if not args.ramp_db_path:
            raise ValueError("Qwen updates enabled but --ramp_db_path is not provided.")
    if isinstance(args.concept_output_dir, str) and args.concept_output_dir.strip() == "":
        args.concept_output_dir = None
    args.debug_save_qwen_raw = bool(args.debug_save_qwen_raw)
    args.kg_enable = bool(args.kg_enable)
    if isinstance(args.kg_html_path, str) and args.kg_html_path.strip() == "":
        args.kg_html_path = None

    return args


if __name__ == "__main__":
    args = parse_args()
    train(args)
