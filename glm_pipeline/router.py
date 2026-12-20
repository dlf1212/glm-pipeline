"""
router.py —— 模型路由与降级恢复状态机

为什么存在：
    高配与兜底的路由，及降级/恢复的多计数器状态机集中于此。
    pipeline.py 只调用 model_for() / note_success() 等接口。

改动会影响什么：
    - 状态机逻辑 → 降级/恢复行为，README「恢复策略」节要同步
    - to_dict/from_dict → 续跑恢复完整性
    - 依赖 pricing + config。

恢复策略（详见 README）：
    降级 → fallback 成功累计 success_since_fb
    success_since_fb >= probe_interval → 触发探测
    探测成功 → consecutive_probe_ok += 1；失败 → 归零
    consecutive_probe_ok >= recover_success_count → 恢复，进入 cooldown
    cooldown 期间：完全不尝试主模型，不探测，不降级
    cooldown 结束：计数器归零
    恢复后再降级 → recover_fail_count += 1，下次 cooldown 指数退避
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from pricing import ModelPrice, get_provider_prices

log = logging.getLogger("pipeline.router")


class ModelRouter:
    def __init__(self, premium_role, premium_model, fallback_model,
                 premium_price: ModelPrice, fallback_price: ModelPrice, *,
                 no_fallback=False, fallback_activated=False,
                 fallback_reason=None, probe_interval=0,
                 recover_success_count=2, cooldown_seconds=60.0,
                 cooldown_max_seconds=600.0, success_since_fb=0,
                 consecutive_probe_ok=0, recover_fail_count=0,
                 cooldown_until=0.0):
        self.premium_role = premium_role
        self.premium_model = premium_model
        self.fallback_model = fallback_model
        self.premium_price = premium_price
        self.fallback_price = fallback_price
        self.no_fallback = no_fallback
        self._fb = fallback_activated
        self._fb_reason = fallback_reason
        self.probe_interval = probe_interval
        self.recover_success_count = recover_success_count
        self.cooldown_seconds = cooldown_seconds
        self.cooldown_max_seconds = cooldown_max_seconds
        self._success_since_fb = success_since_fb
        self._consecutive_probe_ok = consecutive_probe_ok
        self._recover_fail_count = recover_fail_count
        self._cooldown_until = cooldown_until

    def model_for(self, role_key):
        if self._fb:
            return self.fallback_model
        if self.premium_role and role_key == self.premium_role:
            return self.premium_model
        return self.fallback_model

    def is_premium_call(self, role_key):
        return not self._fb and self.premium_role == role_key

    def price_for(self, model: str) -> ModelPrice:
        return (self.premium_price if model == self.premium_model
                else self.fallback_price)

    def in_cooldown(self) -> bool:
        return time.time() < self._cooldown_until

    @property
    def fallback_activated(self) -> bool:
        return self._fb

    @property
    def fallback_reason(self) -> Optional[str]:
        return self._fb_reason

    def activate_fallback(self, reason: str) -> bool:
        if self.no_fallback or self._fb or self.in_cooldown():
            return False
        if self._cooldown_until > 0:
            self._recover_fail_count += 1
        self._fb = True
        self._fb_reason = reason
        self._success_since_fb = 0
        self._consecutive_probe_ok = 0
        log.warning("[FALLBACK] %s -> %s：%s",
                    self.premium_model, self.fallback_model, reason)
        return True

    def note_success(self) -> bool:
        if not self._fb or self.in_cooldown():
            return False
        self._success_since_fb += 1
        if self.probe_interval > 0 and self._success_since_fb >= self.probe_interval:
            self._success_since_fb = 0
            return True
        return False

    def record_probe_result(self, ok: bool) -> bool:
        if ok:
            self._consecutive_probe_ok += 1
            if self._consecutive_probe_ok >= self.recover_success_count:
                self._fb = False
                self._fb_reason = None
                self._consecutive_probe_ok = 0
                cooldown = min(
                    self.cooldown_seconds * (2 ** self._recover_fail_count),
                    self.cooldown_max_seconds)
                self._cooldown_until = time.time() + cooldown
                log.info("[RECOVER] %s 恢复，冷却 %.0fs（恢复后失败 %d 次）",
                         self.premium_model, cooldown, self._recover_fail_count)
                return True
        else:
            self._consecutive_probe_ok = 0
        return False

    def to_dict(self) -> dict:
        return {
            "premium_role": self.premium_role,
            "premium_model": self.premium_model,
            "fallback_model": self.fallback_model,
            "fallback_activated": self._fb,
            "fallback_reason": self._fb_reason,
            "probe_interval": self.probe_interval,
            "recover_success_count": self.recover_success_count,
            "success_since_fb": self._success_since_fb,
            "consecutive_probe_ok": self._consecutive_probe_ok,
            "recover_fail_count": self._recover_fail_count,
            "cooldown_until": self._cooldown_until,
        }

    @classmethod
    def from_dict(cls, d: dict, cfg, no_fallback: bool) -> "ModelRouter":
        pp = get_provider_prices(cfg.provider)
        premium_price = pp.get(cfg.premium_model, cfg.premium_price)
        fallback_price = pp.get(cfg.fallback_model, cfg.fallback_price)
        return cls(
            premium_role=d.get("premium_role", cfg.premium_role),
            premium_model=d.get("premium_model", cfg.premium_model),
            fallback_model=d.get("fallback_model", cfg.fallback_model),
            premium_price=premium_price, fallback_price=fallback_price,
            no_fallback=no_fallback,
            fallback_activated=bool(d.get("fallback_activated")),
            fallback_reason=d.get("fallback_reason"),
            probe_interval=d.get("probe_interval", cfg.fallback_probe_interval),
            recover_success_count=d.get("recover_success_count",
                                        cfg.fallback_recover_success_count),
            cooldown_seconds=cfg.fallback_cooldown_seconds,
            cooldown_max_seconds=cfg.cooldown_max_seconds,
            success_since_fb=d.get("success_since_fb", 0),
            consecutive_probe_ok=d.get("consecutive_probe_ok", 0),
            recover_fail_count=d.get("recover_fail_count", 0),
            cooldown_until=d.get("cooldown_until", 0.0),
        )
