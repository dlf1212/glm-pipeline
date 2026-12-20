"""
logging_setup.py —— 双轨日志 + 轮转 + RunContext

为什么存在：
    run.log（全量行为）、cost_audit.log（TSV 审计）、alert.log（分级告警）
    三路日志，run_id/seq 贯穿所有日志便于跨文件关联。全局变量在多实例场景
    会串号，用 contextvars 封装 RunContext。

改动会影响什么：
    - RunContext 字段 → Formatter 的 %(run_id)s / %(seq)s
    - init_logging 的 handler → 轮转行为、日志路径
    - _SafeRotatingFileHandler → IO 兜底策略
"""
from __future__ import annotations

import logging
import os
import random
import sys
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from logging.handlers import RotatingFileHandler
from typing import Optional


@dataclass
class RunContext:
    run_id: str
    seq: int = 0
    dropped_logs: int = 0

    def next_seq(self) -> int:
        self.seq += 1
        return self.seq


_run_ctx: ContextVar[Optional[RunContext]] = ContextVar("run_ctx", default=None)

log = logging.getLogger("pipeline")
cost_logger = logging.getLogger("pipeline.cost")
alert_logger = logging.getLogger("pipeline.alert")
for _lg in (cost_logger, alert_logger):
    _lg.setLevel(logging.INFO)
    _lg.propagate = False


def current_run_ctx() -> Optional[RunContext]:
    return _run_ctx.get()


class _RunContextFormatter(logging.Formatter):
    def format(self, record):
        ctx = _run_ctx.get()
        record.run_id = ctx.run_id if ctx else "-"
        record.seq = ctx.seq if ctx else 0
        return super().format(record)


class _SafeRotatingFileHandler(RotatingFileHandler):
    def emit(self, record):
        try:
            super().emit(record)
        except (OSError, IOError):
            try:
                super().emit(record)
            except Exception:
                ctx = _run_ctx.get()
                if ctx:
                    ctx.dropped_logs += 1


def init_logging(out_dir: str, cfg, level: int = logging.INFO) -> RunContext:
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ctx = RunContext(run_id=f"{stamp}_{random.randint(100000, 999999)}")
    _run_ctx.set(ctx)

    def _add(lg, fn, fmt):
        p = os.path.abspath(os.path.join(out_dir, fn))
        if any(isinstance(h, logging.FileHandler)
               and os.path.abspath(h.baseFilename) == p for h in lg.handlers):
            return
        h = _SafeRotatingFileHandler(p, maxBytes=cfg.llm.log_max_bytes,
                                     backupCount=cfg.llm.log_backup_count,
                                     encoding="utf-8")
        h.setFormatter(_RunContextFormatter(fmt))
        lg.addHandler(h)

    if not any(isinstance(h, logging.StreamHandler)
               and not isinstance(h, logging.FileHandler) for h in log.handlers):
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(_RunContextFormatter(
            "%(asctime)s %(levelname)-7s [%(run_id)s#%(seq)s] %(message)s",
            datefmt="%H:%M:%S"))
        log.addHandler(sh)

    _add(log, "run.log",
         "%(asctime)s %(levelname)-7s [%(run_id)s#%(seq)s] %(message)s")
    _add(cost_logger, "cost_audit.log", "%(message)s")
    _add(alert_logger, "alert.log",
         "%(asctime)s %(levelname)-7s [%(run_id)s#%(seq)s] %(message)s")

    log.setLevel(level)
    alert_logger.setLevel(logging.WARNING)

    cp = os.path.join(out_dir, "cost_audit.log")
    if not os.path.exists(cp) or os.path.getsize(cp) == 0:
        try:
            cost_logger.info("\t".join([
                "run_id", "seq", "时间", "角色", "阶段", "模型", "是否高配", "状态",
                "prompt", "completion", "thinking", "total",
                "input单价", "output单价", "thinking单价",
                "计价类型", "本次成本(元)", "累计成本(元)",
                "耗时(秒)", "错误码", "请求ID", "finish_reason",
                "prompt字符", "上下文轮数", "命中降级", "重试次数",
            ]))
        except Exception:
            pass

    return ctx


def write_cost_audit(ctx: RunContext, role, phase, model, is_premium, status,
                     p, c, th, t, price, price_kind, cost, cum_cost,
                     elapsed, error_code="-", req_id="-", finish_reason="-",
                     prompt_chars=0, ctx_rounds=0, fb=False, retry=0):
    try:
        cost_logger.info("\t".join([
            ctx.run_id, str(ctx.next_seq()),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            role, phase, model, "Y" if is_premium else "N", status,
            str(p), str(c), str(th), str(t),
            f"{price.input_per_k:.6f}", f"{price.output_per_k:.6f}",
            f"{price.thinking_per_k:.6f}", price_kind,
            f"{cost:.6f}", f"{cum_cost:.6f}",
            f"{elapsed:.2f}", str(error_code), str(req_id), finish_reason,
            str(prompt_chars), str(ctx_rounds), "Y" if fb else "N", str(retry),
        ]))
    except Exception:
        pass


def alert(level: int, msg: str, *args):
    alert_logger.log(level, msg, *args)
