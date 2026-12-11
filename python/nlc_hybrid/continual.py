"""Subsystem 10: Continual Learning Controller & Verified Experience Replay.

Enforces strict safety invariants:
1. Unverified model outputs can NEVER become ground-truth training labels.
2. Validation / test / ood split examples can NEVER enter experience replay.
3. Supports task-balanced replay sampling, optional EWC Fisher penalty,
   skill consolidation, forgetting detection, checkpoint comparison, and rollback.
"""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

try:
    import torch
except ImportError:
    torch = None  # type: ignore


FORBIDDEN_REPLAY_SPLITS = {"validation", "val", "test", "ood"}


@dataclass
class VerifiedExperienceRecord:
    experience_id: str
    source: str
    task: str
    input_text: str
    evidence: str
    outcome: str
    confidence: float
    evaluation_status: str  # must be "verified" to enter replay
    split_origin: str = "production_verified"
    target_label: Optional[Any] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def is_eligible_for_training(self) -> bool:
        if self.evaluation_status != "verified":
            return False
        if self.split_origin.strip().lower() in FORBIDDEN_REPLAY_SPLITS:
            return False
        if not self.evidence.strip() or not self.source.strip():
            return False
        return True


class ExperienceReplayBuffer:
    """Task-balanced replay buffer rejecting unverified and eval-split records."""

    def __init__(self, max_capacity: int = 20_000, seed: int = 202605) -> None:
        self.max_capacity = max_capacity
        self.rng = random.Random(seed)
        self.by_task: Dict[str, List[VerifiedExperienceRecord]] = {}
        self.rejected_log: List[Dict[str, str]] = []

    def add(self, record: VerifiedExperienceRecord) -> bool:
        if record.evaluation_status != "verified":
            self.rejected_log.append(
                {
                    "id": record.experience_id,
                    "reason": f"Unverified output rejected (status={record.evaluation_status})",
                }
            )
            return False
        if record.split_origin.strip().lower() in FORBIDDEN_REPLAY_SPLITS:
            self.rejected_log.append(
                {
                    "id": record.experience_id,
                    "reason": f"Eval split leakage rejected (split={record.split_origin})",
                }
            )
            return False
        if not record.is_eligible_for_training():
            self.rejected_log.append({"id": record.experience_id, "reason": "Missing provenance/evidence"})
            return False

        bucket = self.by_task.setdefault(record.task, [])
        bucket.append(record)
        total = self.total_count()
        if total > self.max_capacity:
            largest_task = max(self.by_task.keys(), key=lambda t: len(self.by_task[t]))
            self.by_task[largest_task].pop(0)
        return True

    def total_count(self) -> int:
        return sum(len(v) for v in self.by_task.values())

    def task_distribution(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self.by_task.items()}

    def sample_task_balanced(self, batch_size: int) -> List[VerifiedExperienceRecord]:
        non_empty = [t for t, v in self.by_task.items() if v]
        if not non_empty or batch_size <= 0:
            return []
        samples: List[VerifiedExperienceRecord] = []
        per_task = max(1, batch_size // len(non_empty))
        for task in sorted(non_empty):
            bucket = self.by_task[task]
            for _ in range(per_task):
                if len(samples) >= batch_size:
                    break
                samples.append(self.rng.choice(bucket))
        while len(samples) < batch_size:
            t = self.rng.choice(non_empty)
            samples.append(self.rng.choice(self.by_task[t]))
        self.rng.shuffle(samples)
        return samples[:batch_size]


class ContinualLearningController:
    """EWC diagonal Fisher stabilizer, forgetting monitor, consolidation & rollback."""

    def __init__(self, ewc_lambda: float = 0.4, forgetting_threshold: float = 0.05) -> None:
        self.ewc_lambda = ewc_lambda
        self.forgetting_threshold = forgetting_threshold
        self.anchor_params: Dict[str, Any] = {}
        self.fisher_diag: Dict[str, Any] = {}
        self.baseline_metrics: Dict[str, float] = {}
        self.snapshots: List[Dict[str, Any]] = []
        self.update_history: List[Dict[str, Any]] = []

    def save_snapshot(self, model: Any, tag: str, metrics: Dict[str, float]) -> int:
        if torch is not None and hasattr(model, "state_dict"):
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            state = copy.deepcopy(model)
        self.snapshots.append(
            {
                "index": len(self.snapshots),
                "tag": tag,
                "metrics": dict(metrics),
                "state": state,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        if not self.baseline_metrics and metrics:
            self.baseline_metrics = dict(metrics)
        return len(self.snapshots) - 1

    def rollback(self, model: Any, snapshot_index: int = -1) -> Dict[str, Any]:
        if not self.snapshots:
            raise RuntimeError("No checkpoint snapshots available for rollback.")
        snap = self.snapshots[snapshot_index]
        if torch is not None and hasattr(model, "load_state_dict"):
            model.load_state_dict(snap["state"], strict=True)
        return {"rolledBackTo": snap["tag"], "index": snap["index"], "metrics": snap["metrics"]}

    def consolidate_fisher(
        self,
        model: Any,
        anchor_losses: Sequence[Any],
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch required for EWC Fisher consolidation.")
        fisher: Dict[str, torch.Tensor] = {
            name: torch.zeros_like(p.data)
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        model.zero_grad(set_to_none=True)
        for loss in anchor_losses:
            loss.backward(retain_graph=True)
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[name] += p.grad.detach().pow(2)
            model.zero_grad(set_to_none=True)
        denom = max(1, len(anchor_losses))
        for name in fisher:
            fisher[name] /= denom
        self.fisher_diag = fisher
        self.anchor_params = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    def ewc_penalty(self, model: Any) -> Any:
        if torch is None:
            return 0.0
        if not self.fisher_diag or not self.anchor_params:
            return torch.tensor(0.0, device=next(model.parameters()).device)
        penalty = torch.tensor(0.0, device=next(model.parameters()).device)
        for name, p in model.named_parameters():
            if name in self.fisher_diag:
                penalty = penalty + torch.sum(
                    self.fisher_diag[name] * (p - self.anchor_params[name]).pow(2)
                )
        return 0.5 * self.ewc_lambda * penalty

    def check_forgetting(self, current_metrics: Dict[str, float]) -> Dict[str, Any]:
        deltas: Dict[str, float] = {}
        regressed_tasks: List[str] = []
        for task, base_val in self.baseline_metrics.items():
            if task not in current_metrics:
                continue
            delta = current_metrics[task] - base_val
            deltas[task] = round(delta, 6)
            if delta < -self.forgetting_threshold:
                regressed_tasks.append(task)
        forgetting_detected = len(regressed_tasks) > 0
        max_drop = min(deltas.values()) if deltas else 0.0
        record = {
            "forgettingDetected": forgetting_detected,
            "regressedTasks": regressed_tasks,
            "maxDrop": round(max_drop, 6),
            "deltas": deltas,
        }
        self.update_history.append(record)
        return record
