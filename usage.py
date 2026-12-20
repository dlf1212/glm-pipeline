"""
usage.py —— Token 用量统计，不碰钱

为什么存在：
    按角色/模型/阶段统计 token，支持"本次"与"累计"双视图。成本由调用方用
    pricing.estimate_cost() 算出后传入 record()，本文件只计数。

改动会影响什么：
    - record() 签名 → pipeline.py 所有调用点
    - merge() → 续跑一致性
    - summary() 字段 → cost_summary.csv / metrics.prom 列
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


def _empty_bucket() -> dict:
    return {"calls": 0, "failed_calls": 0,
            "prompt_tokens": 0, "completion_tokens": 0,
            "thinking_tokens": 0, "total_tokens": 0,
            "elapsed_sec": 0.0, "cost": 0.0}


def _acc(target: dict, key: str, p, c, th, t, elapsed, cost, success):
    b = target.setdefault(key, _empty_bucket())
    b["calls"] += 1
    if not success:
        b["failed_calls"] += 1
    b["prompt_tokens"] += p
    b["completion_tokens"] += c
    b["thinking_tokens"] += th
    b["total_tokens"] += t
    b["elapsed_sec"] += elapsed
    b["cost"] += cost


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


@dataclass
class Usage:
    def to_dict(self):
        import dataclasses
        return dataclasses.asdict(self)
    def __json__(self):
        return self.to_dict()
    prompt: int = 0
    completion: int = 0
    thinking: int = 0
    total: int = 0
    calls: int = 0
    failed_calls: int = 0
    seconds: float = 0.0
    cost: float = 0.0
    per_role: dict = field(default_factory=dict)
    per_model: dict = field(default_factory=dict)
    per_phase: dict = field(default_factory=dict)
    durations: List[float] = field(default_factory=list)

    def to_dict(self):
        import dataclasses
        return dataclasses.asdict(self)

    def __json__(self):
        return self.to_dict()

    def _asdict(self):
        return self.to_dict()

    def __iter__(self):
        return iter(self.to_dict())

    def record(self, tokens: Tuple[int, int, int, int], elapsed: float,
               cost: float, role: Optional[str], model: Optional[str],
               phase: Optional[str], success: bool) -> None:
        p, c, th, t = tokens
        self.prompt += p
        self.completion += c
        self.thinking += th
        self.total += t
        self.calls += 1
        if not success:
            self.failed_calls += 1
        self.seconds += elapsed
        self.cost += cost
        self.durations.append(elapsed)
        if role:
            _acc(self.per_role, role, p, c, th, t, elapsed, cost, success)
        if model:
            _acc(self.per_model, model, p, c, th, t, elapsed, cost, success)
        if phase:
            _acc(self.per_phase, phase, p, c, th, t, elapsed, cost, success)

    def merge(self, s: dict) -> None:
        if not s:
            return
        for f, attr in (("prompt_tokens", "prompt"), ("completion_tokens", "completion"),
                        ("thinking_tokens", "thinking"), ("total_tokens", "total"),
                        ("calls", "calls"), ("failed_calls", "failed_calls")):
            setattr(self, attr, getattr(self, attr) + s.get(f, 0))
        self.seconds += s.get("elapsed_sec", 0.0)
        self.cost += s.get("cost", 0.0)
        for fname in ("per_role", "per_model", "per_phase"):
            for k, d in (s.get(fname) or {}).items():
                b = getattr(self, fname).setdefault(k, _empty_bucket())
                for kk in b:
                    b[kk] += d.get(kk, 0)

    def diff(self, other: "Usage") -> Dict[str, float]:
        return {
            "prompt": self.prompt - other.prompt,
            "completion": self.completion - other.completion,
            "total": self.total - other.total,
            "calls": self.calls - other.calls,
            "cost": round(self.cost - other.cost, 6),
        }

    def summary(self) -> dict:
        def _r(d):
            return {k: {**v, "elapsed_sec": round(v["elapsed_sec"], 1),
                        "cost": round(v["cost"], 6)} for k, v in d.items()}
        dur = sorted(self.durations)
        return {
            "calls": self.calls, "failed_calls": self.failed_calls,
            "prompt_tokens": self.prompt, "completion_tokens": self.completion,
            "thinking_tokens": self.thinking, "total_tokens": self.total,
            "elapsed_sec": round(self.seconds, 1), "cost": round(self.cost, 6),
            "per_role": _r(self.per_role), "per_model": _r(self.per_model),
            "per_phase": _r(self.per_phase),
            "duration_p50": round(_percentile(dur, 0.50), 3),
            "duration_p95": round(_percentile(dur, 0.95), 3),
            "duration_p99": round(_percentile(dur, 0.99), 3),
        }
