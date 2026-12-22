"""Experiment configuration & result schemas for the automated research loop."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ExperimentSpec:
    """Declarative specification for a single reproducible experiment."""

    exp_id: str
    track: str  # e.g., "feature", "loss", "arch", "news", "ensemble"
    hypothesis: str
    family: str  # "ridge", "lgbm", "nn", "ensemble"
    feature_set: str = "price"  # "price", "price_news", "price_highrel_news", etc.
    target_mode: str = "csz"  # "raw", "csz", "csrank"
    seeds: List[int] = field(default_factory=lambda: [42, 1024, 2026])
    params: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentSpec":
        return cls(
            exp_id=d["exp_id"],
            track=d.get("track", "general"),
            hypothesis=d.get("hypothesis", ""),
            family=d["family"],
            feature_set=d.get("feature_set", "price"),
            target_mode=d.get("target_mode", "csz"),
            seeds=list(d.get("seeds", [42, 1024, 2026])),
            params=dict(d.get("params", {})),
            notes=d.get("notes", ""),
        )


@dataclass
class ExperimentRecord:
    """Persisted record in registry.jsonl (Test metrics strictly omitted until Vault unlock)."""

    exp_id: str
    timestamp: str
    track: str
    family: str
    feature_set: str
    target_mode: str
    hypothesis: str
    params: Dict[str, Any]
    seeds: List[int]
    duration_sec: float
    status: str  # "PROMOTED", "KEPT", "DISCARDED", "FAILED"
    decision_reason: str
    # Metrics (Train & Val only! Test stays locked in preds_test.parquet)
    train_rank_ic: float = 0.0
    train_mse: float = 0.0
    val_rank_ic: float = 0.0
    val_rank_ic_seed_std: float = 0.0
    val_icir: float = 0.0
    val_win_rate: float = 0.0
    val_mse: float = 0.0
    val_ls_bps: float = 0.0
    # Composite selection score (strictly Val-based)
    selection_score: float = 0.0
    pred_dir: str = ""
    error_msg: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
