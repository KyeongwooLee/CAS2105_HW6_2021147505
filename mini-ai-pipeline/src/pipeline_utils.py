# src/pipeline_utils.py
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
from datasets import load_dataset
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Config dataclass 
# -----------------------------
@dataclass
class DataConfig:
    dataset_name: str = "paws"
    subset: str = "labeled_final"      # paws 대표 subset
    sample_size: int = 1000            
    dev_size: int = 700                # dev/test split (dev is for threshold tuning)
    seed: int = 42


@dataclass
class ModelConfig:
    embed_model: str = "sentence-transformers/paraphrase-MiniLM-L6-v2"
    normalize_embeddings: bool = True
    batch_size: int = 64


@dataclass
class ThresholdConfig:
    search_threshold: bool = True
    threshold_grid: Optional[List[float]] = None
    fixed_threshold_baseline: float = 0.30
    fixed_threshold_embed: float = 0.70


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


# -----------------------------
# Dataset
# -----------------------------
def load_paws_pairs(cfg: DataConfig) -> Tuple[List[str], List[str], List[int]]:
    """
    Load PAWS pairs from Hugging Face
    
    return: sentence1, sentence2, label.
    """
    set_seed(cfg.seed)

    ds = load_dataset(cfg.dataset_name, cfg.subset)

    # merge split(train/val/test) into one dataset
    all_rows = []
    for split in ds.keys():
        all_rows.extend(ds[split])

    if cfg.sample_size is not None and cfg.sample_size < len(all_rows):
        all_rows = random.sample(all_rows, cfg.sample_size)

    s1 = [r["sentence1"] for r in all_rows]
    s2 = [r["sentence2"] for r in all_rows]
    y = [int(r["label"]) for r in all_rows]

    return s1, s2, y


def dev_test_split(
    s1: List[str],
    s2: List[str],
    y: List[int],
    dev_size: int,
    seed: int = 42,
) -> Dict[str, Tuple[List[str], List[str], List[int]]]:
    """
    Split dev/test set Randomly.
    """
    set_seed(seed)

    idx = [i for i in range(len(y))]

    random.shuffle(idx)

    dev_idx = idx[:dev_size]
    test_idx = idx[dev_size:]

    random.shuffle(dev_idx)
    random.shuffle(test_idx)

    def take(idxs):
        return [s1[i] for i in idxs], [s2[i] for i in idxs], [y[i] for i in idxs]

    return {
        "dev": take(dev_idx),
        "test": take(test_idx),
    }


# -----------------------------
# Metrics / Thresholding
# -----------------------------
def predict_from_scores(scores: List[float], threshold: float) -> List[int]:
    """Return 1 if score >= threshold else 0."""
    return [1 if s >= threshold else 0 for s in scores]


def f1_from_scores(scores: List[float], labels: List[int], threshold: float) -> float:
    """Calculate f1-score from prediction scores."""
    preds = predict_from_scores(scores, threshold)
    return f1_score(labels, preds)


def search_best_threshold(scores: List[float], labels: List[int], grid: List[float]) -> Tuple[float, float]:
    best_t, best_f1 = 0.0, -1.0
    for t in grid:
        cur = f1_from_scores(scores, labels, t)
        if cur > best_f1:
            best_f1 = cur
            best_t = t
    return best_t, best_f1


# -----------------------------
# Baseline: Jaccard overlap
# -----------------------------
def tokenize_to_word(text: str) -> List[str]:
    """Split text to words."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def jaccard_similarity(a: str, b: str) -> float:
    """
    Calculate jaccard similarity.

    return: jaccard similarity score
    """
    A = set(tokenize_to_word(a))
    B = set(tokenize_to_word(b))
    if not A and not B:
        return 1.0
    union = A | B
    if not union:
        return 0.0
    return len(A & B) / len(union)


def baseline_jaccard_scores(s1: List[str], s2: List[str]) -> List[float]:
    return [jaccard_similarity(a, b) for a, b in zip(s1, s2)]


# -----------------------------
# Pipeline: Sentence Embedding + Cosine similarity
# -----------------------------
def embed_cosine_scores(
    s1: List[str],
    s2: List[str],
    model_name: str,
    batch_size: int = 64,
    normalize_embeddings: bool = True,
) -> List[float]:
    """
    Compute pairwise cosine similarity scores between sentence embeddings.

    return: cosine similarity score
    """
    from sentence_transformers import SentenceTransformer  # local import to keep module lightweight

    model = SentenceTransformer(model_name)
    e1 = model.encode(s1, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=normalize_embeddings)
    e2 = model.encode(s2, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=normalize_embeddings)

    e1 = np.asarray(e1)
    e2 = np.asarray(e2)

    scores = np.diag(cosine_similarity(e1, e2))

    return scores.tolist()

def show_qualitative_examples(
    s1: List[str],
    s2: List[str],
    y_true: List[int],
    scores: List[float],
    threshold: float,
    k: int = 5,
    only_errors: bool = True,
) -> None:
    preds = predict_from_scores(scores, threshold)
    shown = 0
    for i in range(len(y_true)):
        if only_errors and preds[i] == y_true[i]:
            continue
        print("=" * 80)
        print(f"GT={y_true[i]} | Pred={preds[i]} | score={scores[i]:.4f}")
        print("S1:", s1[i])
        print("S2:", s2[i])
        shown += 1
        if shown >= k:
            break
            
# -----------------------------
# End-to-end experiments
# -----------------------------
def run_experiment(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    th_cfg: ThresholdConfig,
) -> Dict[str, Dict[str, float]]:
    """
    return: A dict with dev/test F1 and chosen thresholds for:
      - baseline (Jaccard)
      - embedding pipeline
    """
    # set threshold grid default
    if th_cfg.threshold_grid is None:
        th_cfg.threshold_grid = [i / 100 for i in range(0, 101)]

    s1, s2, y = load_paws_pairs(data_cfg)
    splits = dev_test_split(s1, s2, y, dev_size=data_cfg.dev_size, seed=data_cfg.seed)
    dev_s1, dev_s2, dev_y = splits["dev"]
    test_s1, test_s2, test_y = splits["test"]

    # Naive baseline
    dev_base_scores = baseline_jaccard_scores(dev_s1, dev_s2)
    test_base_scores = baseline_jaccard_scores(test_s1, test_s2)

    if th_cfg.search_threshold:
        base_t, base_dev_f1 = search_best_threshold(dev_base_scores, dev_y, th_cfg.threshold_grid)
    else:
        base_t = th_cfg.fixed_threshold_baseline
        base_dev_f1 = f1_from_scores(dev_base_scores, dev_y, base_t)
    base_test_f1 = f1_from_scores(test_base_scores, test_y, base_t)

    # AI pipeline 
    dev_emb_scores = embed_cosine_scores(
        dev_s1, dev_s2,
        model_name=model_cfg.embed_model,
        batch_size=model_cfg.batch_size,
        normalize_embeddings=model_cfg.normalize_embeddings,
    )
    test_emb_scores = embed_cosine_scores(
        test_s1, test_s2,
        model_name=model_cfg.embed_model,
        batch_size=model_cfg.batch_size,
        normalize_embeddings=model_cfg.normalize_embeddings,
    )

    if th_cfg.search_threshold:
        emb_t, emb_dev_f1 = search_best_threshold(dev_emb_scores, dev_y, th_cfg.threshold_grid)
    else:
        emb_t = th_cfg.fixed_threshold_embed
        emb_dev_f1 = f1_from_scores(dev_emb_scores, dev_y, emb_t)
    emb_test_f1 = f1_from_scores(test_emb_scores, test_y, emb_t)

    return {
        "baseline": {
            "threshold": float(base_t),
            "dev_f1": float(base_dev_f1),
            "test_f1": float(base_test_f1),
        },
        "pipeline": {
            "threshold": float(emb_t),
            "dev_f1": float(emb_dev_f1),
            "test_f1": float(emb_test_f1),
        },
        "meta": {
            "total": len(y),
            "dev": len(dev_y),
            "test": len(test_y),
            "dev_pos_ratio": float(sum(dev_y) / max(1, len(dev_y))),
            "test_pos_ratio": float(sum(test_y) / max(1, len(test_y))),
        }
    }
