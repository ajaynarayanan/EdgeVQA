import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional
import evaluate

# ---------- normalization ----------
_PUNCT_RE = re.compile(r"[^\w\s]")

def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = _PUNCT_RE.sub("", s)
    s = re.sub(r"\s+", " ", s)
    return s

# ---------- golds ----------
def _majority_gold(row: Dict[str, Any]) -> str:
    """Majority vote over row['answers']; force 'unanswerable' if answer_type says so."""
    if str(row.get("answer_type", "")).lower() == "unanswerable" or row.get("answerable") in (0, "0", False):
        return "unanswerable"
    answers = row.get("answers", [])
    if not answers:
        return "unanswerable"
    collected = []
    for a in answers:
        if isinstance(a, dict):
            ans = a.get("answer", "")
        else:
            ans = str(a)
        ans = ans.strip().lower()
        if ans and ans != "unanswerable":
            collected.append(ans)
    if not collected:
        return "unanswerable"
    return Counter(collected).most_common(1)[0][0]

def _all_golds(row: Dict[str, Any]) -> List[str]:
    """All annotator strings (for soft accuracy)."""
    out = []
    for a in (row.get("answers") or []):
        ans = (a.get("answer") if isinstance(a, dict) else str(a)) or ""
        ans = ans.strip()
        if ans:
            out.append(ans)
    return out

# ---------- metrics ----------
def _em(pred: str, gold: str) -> bool:
    return _norm(pred) == _norm(gold)

def _vqa_soft_acc(pred: str, golds: List[str]) -> float:
    """min(1, matches/3) across all annotator answers (VQA-style)."""
    if not golds:
        return 0.0
    pn = _norm(pred)
    matches = sum(1 for g in golds if _norm(g) == pn)
    return min(1.0, matches / 3.0)

def _maybe_eval_extrinsics(preds: List[str], refs_single: List[str]):
    """Optional BLEU-4 / METEOR / CIDEr via `evaluate` if available."""
    bleu4 = meteor = cider = None
    # BLEU expects list[str], refs as list[list[str]]
    bleu = evaluate.load("bleu")
    meteor_metric = evaluate.load("meteor")
    try:
        cider_metric = evaluate.load("cider")
    except Exception:
        cider_metric = None

    bleu4 = bleu.compute(predictions=preds, references=[[r] for r in refs_single]).get("bleu")
    meteor = meteor_metric.compute(predictions=preds, references=[[r] for r in refs_single]).get("meteor")
    if cider_metric:
        cider = cider_metric.compute(predictions=preds, references=[[r] for r in refs_single]).get("cider")

    return bleu4, meteor, cider

# ---------- main API ----------
def evaluate_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    results: list of dicts like
      {
        "input": [...messages...],
        "output": "model text",
        "row": {
           "image": ...,
           "question": ...,
           "answers": [{"answer": "...", "answer_confidence": "yes"}, ...],
           "answer_type": "unanswerable"|"yes/no"|"number"|"other",
           "answerable": 0|1
        }
      }
    """
    preds, maj_golds, all_golds, types = [], [], [], []

    unans_pred = unans_gold = unans_tp = unans_fp = unans_fn = 0

    for r in results:
        pred = str(r.get("output", ""))
        row = r.get("row", {})
        maj = _majority_gold(row)
        golds = _all_golds(row)
        atype = (row.get("answer_type") or "unknown").lower()

        preds.append(pred)
        maj_golds.append(maj)
        all_golds.append(golds)
        types.append(atype)

        # unanswerable quick report
        p_is_u = (_norm(pred) == "unanswerable")
        g_is_u = (atype == "unanswerable") or (row.get("answerable") in (0, "0", False))
        unans_pred += int(p_is_u)
        unans_gold += int(g_is_u)
        unans_tp += int(p_is_u and g_is_u)
        unans_fp += int(p_is_u and not g_is_u)
        unans_fn += int((not p_is_u) and g_is_u)

    N = len(preds)
    if N == 0:
        return {"error": "no results provided"}

    # EM / soft accuracy (overall)
    em_sum = sum(1.0 for p, g in zip(preds, maj_golds) if _em(p, g))
    soft_sum = sum(_vqa_soft_acc(p, gs) for p, gs in zip(preds, all_golds))
    overall = {
        "samples": N,
        "EM": em_sum / N,
        "VQA_SoftAcc": soft_sum / N,
    }

    # per answer_type
    per_type = defaultdict(lambda: {"n": 0, "EM": 0.0, "VQA_SoftAcc": 0.0})
    for p, g, gs, t in zip(preds, maj_golds, all_golds, types):
        per_type[t]["n"] += 1
        per_type[t]["EM"] += 1.0 if _em(p, g) else 0.0
        per_type[t]["VQA_SoftAcc"] += _vqa_soft_acc(p, gs)
    for t, d in per_type.items():
        n = d["n"] or 1
        d["EM"] /= n
        d["VQA_SoftAcc"] /= n

    # optional BLEU-4 / METEOR / CIDEr vs majority golds
    bleu4, meteor, cider = _maybe_eval_extrinsics(preds, maj_golds)
    if bleu4 is not None: overall["BLEU4"] = bleu4
    if meteor is not None: overall["METEOR"] = meteor
    if cider  is not None: overall["CIDEr"]  = cider

    # unanswerable report
    unans_prec = unans_tp / max(1, unans_tp + unans_fp)
    unans_rec  = unans_tp / max(1, unans_gold)
    unans_f1   = 2 * unans_prec * unans_rec / max(1e-8, unans_prec + unans_rec)
    unans = {
        "pred_unanswerable": unans_pred,
        "gold_unanswerable": unans_gold,
        "precision": unans_prec,
        "recall": unans_rec,
        "f1": unans_f1,
    }

    return {"overall": overall, "per_answer_type": dict(per_type), "unanswerable": unans}
