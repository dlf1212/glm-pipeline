"""
pipeline.py —— 四角色编排、预算控制、调用入口

为什么存在：
    编排 architect → developer（澄清+校验）→ auditor → optimizer（迭代）
    的主流程。注入防护和代码校验在 guards.py，计费在 pricing.py，
    用量统计在 usage.py，路由在 router.py，本文件只做编排和预算。

改动会影响什么：
    - chat() 的重试/降级/预算逻辑 → 成本与稳定性
    - 各 run_* 方法 → 角色行为与中间产物
    - 依赖 guards/pricing/usage/router/logging_setup/config。
"""
from __future__ import annotations

import logging
import os
import random
import time
from typing import Dict, List, Optional, Tuple

from openai import (
    OpenAI, APIError, APITimeoutError, APIConnectionError,
    RateLimitError, InternalServerError, AuthenticationError, BadRequestError,
)

from config import Config, RoleConfig, ORDER, DEPS
from guards import (
    isolate_block, ISOLATION_SYSTEM_NOTICE, apply_injection_policy,
    validate_code, extract_clarifications, extract_iteration_decision,
)
from logging_setup import current_run_ctx, write_cost_audit, alert
from pricing import (
    segment_price, estimate_cost, warn_if_inferred_threshold,
)
from router import ModelRouter
from usage import Usage

# ==== Usage JSON 序列化兜底 ====
import json as _json
_orig_dumps = _json.dumps
def _usage_json_default(o):
    try:
        import dataclasses
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)
    except Exception:
        pass
    if hasattr(o, 'to_dict'):
        return o.to_dict()
    return str(o)
def _patched_dumps(obj, *a, **k):
    k.setdefault('default', _usage_json_default)
    return _orig_dumps(obj, *a, **k)
_json.dumps = _patched_dumps
# ==== 兜底结束 ====


log = logging.getLogger("pipeline.core")

QUOTA_EXHAUSTED_CODES = {1113, 1308, 1310, 1316, 1317, 1318, 1319, 1320, 1321}
OVERLOADED_CODES = {1305}
CONTEXT_OVERFLOW_KEYWORDS = (
    "context length", "context_length", "maximum context",
    "context window", "too long", "prompt is too long", "token limit",
)
RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError,
             InternalServerError)


class ChatError(RuntimeError):
    def __init__(self, msg, *, context_overflow=False, biz_code=None,
                 budget_exceeded=False):
        super().__init__(msg)
        self.context_overflow = context_overflow
        self.biz_code = biz_code
        self.budget_exceeded = budget_exceeded


def _coerce_int(v):
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def extract_business_code(err):
    body = getattr(err, "body", None)
    if isinstance(body, dict):
        v = _coerce_int(body.get("code"))
        if v is not None:
            return v
        e = body.get("error")
        if isinstance(e, dict):
            v = _coerce_int(e.get("code"))
            if v is not None:
                return v
        msg = body.get("message", "")
        if isinstance(msg, str):
            for sep in ("code:", "code："):
                if sep in msg:
                    try:
                        return _coerce_int(msg.split(sep)[-1].split(",")[0].strip())
                    except Exception:
                        pass
    s = str(err)
    for sep in ("code:", "code："):
        if sep in s:
            try:
                return _coerce_int(s.split(sep)[-1].split(",")[0].strip())
            except Exception:
                pass
    return None


def extract_request_id(r):
    for n in ("id", "request_id", "_request_id"):
        v = getattr(r, n, None)
        if v:
            return str(v)
    return ""


def count_tokens(text: str) -> int:
    try:
        import tiktoken
        enc = tiktoken.get_encoding("glm4")
        return len(enc.encode(text, disallowed_special=()))
    except Exception:
        return max(1, len(text) // 2)


def truncate_tokens(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("glm4")
        ids = enc.encode(text, disallowed_special=())
        if len(ids) <= limit:
            return text
        return enc.decode(ids[:limit]) + f"\n...[截断，原 {len(ids)}t]"
    except Exception:
        chars = limit * 2
        if len(text) <= chars:
            return text
        return text[:chars] + f"\n...[粗估截断，原 {len(text)} 字符]"


class Pipeline:
    def __init__(self, client: OpenAI, cfg: Config, router: ModelRouter, *,
                 max_cost: Optional[float] = None):
        self.client = client
        self.cfg = cfg
        self.router = router
        self._thinking = cfg.llm.thinking in ("enabled", "auto")
        self.max_cost = max_cost if max_cost and max_cost > 0 else None
        self._budget_hit = False
        self._warned = False
        self._precheck_cache: Dict[Tuple[str, int], Tuple[bool, float]] = {}
        self._consecutive_fail = 0
        self._probe_daily_count = 0

        warn_if_inferred_threshold(cfg.llm.output_segment_threshold_tokens)

    def _price(self, model: str):
        return self.router.price_for(model)

    def _cost(self, model, p, c, th):
        eff, _ = segment_price(model, p, c, self._price(model),
                               input_threshold_tokens=self.cfg.llm.input_segment_threshold_tokens,
                               output_threshold_tokens=self.cfg.llm.output_segment_threshold_tokens)
        return estimate_cost(eff, p, c, th), eff

    def _failed_cost(self, model, prompt_tokens):
        ratio = self.cfg.llm.failed_call_cost_ratio
        if ratio <= 0:
            return 0.0
        eff, _ = segment_price(model, prompt_tokens, 0, self._price(model),
                               input_threshold_tokens=self.cfg.llm.input_segment_threshold_tokens,
                               output_threshold_tokens=self.cfg.llm.output_segment_threshold_tokens)
        return prompt_tokens / 1000 * eff.input_per_k * ratio

    def _precheck_budget(self, prompt_tokens: int, model: str, cum: Usage):
        if self.max_cost is None:
            return
        key = (model, prompt_tokens)
        cached = self._precheck_cache.get(key)
        if cached is not None:
            allowed, projected = cached
        else:
            est, _ = self._cost(model, prompt_tokens,
                                self.cfg.llm.max_tokens, 0)
            projected = cum.cost + est
            allowed = projected <= self.max_cost
            self._precheck_cache[key] = (allowed, projected)

        if not allowed:
            raise ChatError(
                f"预算预校验失败：预计累计 {projected:.4f} > 上限 {self.max_cost:.4f}",
                budget_exceeded=True)
        warn_line = self.max_cost * self.cfg.llm.budget_warn_ratio
        if not self._warned and projected > warn_line:
            self._warned = True
            log.warning("[BUDGET-WARN] 预计 %.4f > 预警线 %.4f", projected, warn_line)
            alert(logging.WARNING, "[BUDGET-WARN] 预计 %.4f / 上限 %.4f",
                  projected, self.max_cost)

    def _record(self, cum: Usage, run: Usage, role, model, is_premium, phase,
                status, tokens, price_kind: str, elapsed, code, req_id,
                finish_reason, prompt_chars, ctx_rounds, fb, retry, success):
        eff, _ = segment_price(
            model, tokens[0], tokens[1], self._price(model),
            input_threshold_tokens=self.cfg.llm.input_segment_threshold_tokens,
            output_threshold_tokens=self.cfg.llm.output_segment_threshold_tokens)
        cost = estimate_cost(eff, *tokens[:3])
        cum.record(tokens, elapsed, cost, role, model, phase, success)
        run.record(tokens, elapsed, cost, role, model, phase, success)
        ctx = current_run_ctx()
        if ctx:
            write_cost_audit(ctx, role, phase, model, is_premium, status,
                             tokens[0], tokens[1], tokens[2], tokens[3],
                             eff, price_kind, cost, cum.cost, elapsed,
                             code, req_id, finish_reason, prompt_chars,
                             ctx_rounds, fb, retry)
        if not success:
            self._consecutive_fail += 1
            if self._consecutive_fail >= self.cfg.llm.consecutive_fail_alert:
                alert(logging.ERROR, "[CONSECUTIVE-FAIL] %d 次连续失败",
                      self._consecutive_fail)
        else:
            self._consecutive_fail = 0
        if success:
            if self.router.note_success():
                self._probe(cum, run)

    def _probe(self, cum: Usage, run: Usage):
        if self._probe_daily_count >= self.cfg.llm.probe_daily_limit:
            log.info("[PROBE] 已达单日上限 %d，停止探测", self.cfg.llm.probe_daily_limit)
            return
        est_cost, _ = self._cost(self.cfg.llm.premium_model, 10, 8, 0)
        if est_cost > self.cfg.llm.probe_cost_limit:
            log.info("[PROBE] 预估成本 %.4f > 上限 %.4f，跳过",
                     est_cost, self.cfg.llm.probe_cost_limit)
            return
        log.info("[PROBE] 试探 %s", self.cfg.llm.premium_model)
        self._probe_daily_count += 1
        try:
            resp = self.client.chat.completions.create(
                model=self.cfg.llm.premium_model,
                messages=[{"role": "user", "content": "READY"}],
                max_tokens=8, temperature=0)
            tokens = self._extract_tokens(resp.usage)
            self._record(cum, run, "probe", self.cfg.llm.premium_model,
                         True, "fallback-probe", "成功", tokens, "基础",
                         0.0, "-", extract_request_id(resp), "-", 0, 0,
                         True, 1, True)
            self.router.record_probe_result(True)
        except Exception:
            self.router.record_probe_result(False)
            log.info("[PROBE] 高配仍不可用")

    @staticmethod
    def _extract_tokens(u):
        if not u:
            return (0, 0, 0, 0)
        p = getattr(u, "prompt_tokens", 0) or 0
        c = getattr(u, "completion_tokens", 0) or 0
        t = getattr(u, "total_tokens", 0) or 0
        th = getattr(u, "thinking_tokens", None)
        if th is None:
            det = getattr(u, "completion_tokens_details", None)
            th = getattr(det, "reasoning_tokens", 0) if det else 0
        return (p, c, th or 0, t)

    def chat(self, role: RoleConfig, messages: List[dict],
             cum: Usage, run: Usage, phase: str, ctx_rounds: int = 0) -> str:
        if self._budget_hit:
            raise ChatError("预算已超支，中止", budget_exceeded=True)
        last_err = None
        attempt = 0
        role_start = time.perf_counter()
        prompt_chars = sum(len(m.get("content", "")) for m in messages
                           if isinstance(m.get("content"), str))
        prompt_text = "\n".join(m.get("content", "") for m in messages
                                if isinstance(m.get("content"), str))
        prompt_tokens = count_tokens(prompt_text)

        while attempt < self.cfg.llm.max_retry:
            if time.perf_counter() - role_start > self.cfg.llm.max_retry_total_timeout:
                raise ChatError(f"{role.title} 重试累计超 "
                                f"{self.cfg.llm.max_retry_total_timeout:.0f}s")
            attempt += 1
            model = self.router.model_for(role.name)
            is_premium = self.router.is_premium_call(role.name)
            start = time.perf_counter()

            log.info("[call] role=%s phase=%s model=%s a=%d/%d",
                     role.name, phase, model, attempt, self.cfg.llm.max_retry)

            try:
                self._precheck_budget(prompt_tokens, model, cum)
            except ChatError:
                self._budget_hit = True
                alert(logging.ERROR, "[BUDGET-EXCEEDED] 预校验拦截，累计 %.4f",
                      cum.cost)
                raise

            kwargs = {"model": model, "messages": messages,
                      "temperature": role.temperature,
                      "max_tokens": self.cfg.llm.max_tokens}
            if self._thinking:
                kwargs["extra_body"] = {"thinking": {"type": "enabled"}}

            try:
                resp = self.client.chat.completions.create(**kwargs)
            except BadRequestError as e:
                el = time.perf_counter() - start
                msg = str(e).lower()
                code = extract_business_code(e)
                if any(k in msg for k in CONTEXT_OVERFLOW_KEYWORDS):
                    self._record(cum, run, role.name, model, is_premium, phase,
                                 "失败-上下文超长", (prompt_tokens, 0, 0, 0),
                                 "基础", el, code or 400, "-", "-",
                                 prompt_chars, ctx_rounds, False, attempt, False)
                    raise ChatError(f"上下文超长：{e}", context_overflow=True,
                                    biz_code=code) from e
                if self._thinking and self.cfg.llm.thinking == "auto":
                    log.warning("[!] thinking 被拒，降级 disabled")
                    self._thinking = False
                    attempt -= 1
                    continue
                self._record(cum, run, role.name, model, is_premium, phase,
                             "失败-400", (0, 0, 0, 0), "基础", el,
                             code or 400, "-", "-", prompt_chars, ctx_rounds,
                             False, attempt, False)
                raise ChatError(f"400：{e}", biz_code=code) from e
            except AuthenticationError as e:
                el = time.perf_counter() - start
                self._record(cum, run, role.name, model, is_premium, phase,
                             "失败-401", (0, 0, 0, 0), "基础", el,
                             401, "-", "-", prompt_chars, ctx_rounds,
                             False, attempt, False)
                raise ChatError(f"401：{e}") from e
            except RateLimitError as e:
                el = time.perf_counter() - start
                code = extract_business_code(e)
                self._record(cum, run, role.name, model, is_premium, phase,
                             "失败-429", (prompt_tokens, 0, 0, 0), "基础",
                             el, code or 429, "-", "-", prompt_chars,
                             ctx_rounds, self.router.fallback_activated,
                             attempt, False)
                if (is_premium and code in QUOTA_EXHAUSTED_CODES
                        and not self.router.no_fallback):
                    if self.router.activate_fallback(f"{model} code={code}"):
                        alert(logging.WARNING, "[FALLBACK] %s code=%s", model, code)
                    attempt -= 1
                    continue
                if (is_premium and code in OVERLOADED_CODES
                        and not self.router.no_fallback):
                    if self.router.activate_fallback(f"{model} 过载 code={code}"):
                        alert(logging.WARNING, "[FALLBACK] 过载 %s", model)
                    attempt -= 1
                    continue
                last_err = e
                wait = self.cfg.llm.retry_base * (2 ** (attempt - 1)) * random.uniform(0.8, 1.2)
                log.warning("[!] 429 code=%s，%.1fs 后重试", code, wait)
                if attempt < self.cfg.llm.max_retry:
                    time.sleep(wait)
                continue
            except RETRYABLE as e:
                el = time.perf_counter() - start
                last_err = e
                self._record(cum, run, role.name, model, is_premium, phase,
                             f"失败-{type(e).__name__}", (prompt_tokens, 0, 0, 0),
                             "基础", el, type(e).__name__, "-", "-",
                             prompt_chars, ctx_rounds,
                             self.router.fallback_activated, attempt, False)
                wait = self.cfg.llm.retry_base * (2 ** (attempt - 1)) * random.uniform(0.8, 1.2)
                log.warning("[!] %s，%.1fs 重试", type(e).__name__, wait)
                if attempt < self.cfg.llm.max_retry:
                    time.sleep(wait)
                continue
            except APIError as e:
                el = time.perf_counter() - start
                self._record(cum, run, role.name, model, is_premium, phase,
                             "失败-API", (0, 0, 0, 0), "基础", el,
                             type(e).__name__, "-", "-", prompt_chars,
                             ctx_rounds, False, attempt, False)
                raise ChatError(f"API：{e}") from e

            el = time.perf_counter() - start
            req_id = extract_request_id(resp)
            tokens = self._extract_tokens(resp.usage)

            if not resp.choices:
                self._record(cum, run, role.name, model, is_premium, phase,
                             "失败-无响应", tokens, "基础", el, "-", req_id,
                             "-", prompt_chars, ctx_rounds, False, attempt, False)
                raise ChatError("无 choices")

            choice = resp.choices[0]
            raw = choice.message.content
            content = raw.strip() if isinstance(raw, str) else ""
            finish = choice.finish_reason or "-"

            if finish == "length":
                self._record(cum, run, role.name, model, is_premium, phase,
                             "成功-截断", tokens, "基础", el, "-", req_id,
                             finish, prompt_chars, ctx_rounds, False, attempt, True)
                if content:
                    if len(content) > self.cfg.llm.max_output_chars:
                        content = content[:self.cfg.llm.max_output_chars] + "\n...[超长截断]"
                    log.warning("[!] %s 输出达到 max_tokens 上限，已保留现有内容 (%d 字符)", role.title, len(content))
                    return content
                if self._thinking:
                    log.warning("[!] %s 截断且 content 为空（思考耗尽配额），关闭 thinking 重试", role.title)
                    self._thinking = False
                    attempt -= 1
                    continue
                raise ChatError(f"{role.title} 输出被截断且为空")

            if not content:
                last_err = ChatError("空内容")
                self._record(cum, run, role.name, model, is_premium, phase,
                             "失败-空内容", tokens, "基础", el, "-", req_id,
                             finish, prompt_chars, ctx_rounds, False, attempt, False)
                if attempt < self.cfg.llm.max_retry:
                    w = self.cfg.llm.retry_base * (2 ** (attempt - 1)) * random.uniform(0.8, 1.2)
                    time.sleep(w)
                continue

            if len(content) > self.cfg.llm.max_output_chars:
                content = content[:self.cfg.llm.max_output_chars] + "\n...[超长截断]"

            self._record(cum, run, role.name, model, is_premium, phase,
                         "成功", tokens, "基础", el, "-", req_id, finish,
                         prompt_chars, ctx_rounds, False, attempt, True)

            if self.max_cost is not None and cum.cost > self.max_cost:
                self._budget_hit = True
                log.error("[BUDGET] 累计 %.4f > 上限 %.4f", cum.cost, self.max_cost)
                alert(logging.ERROR, "[BUDGET] %.4f > %.4f", cum.cost, self.max_cost)

            log.info("[ok] model=%s chars=%d tokens=%d el=%.1fs",
                     model, len(content), tokens[3], el)
            return content

        raise ChatError(f"{role.title} 连续 {self.cfg.llm.max_retry} 次失败") from last_err

    def _call(self, role_key, build, cum, run, phase, ctx_rounds=0):
        role = self.cfg.roles[role_key]
        steps = self.cfg.flow.context_scale_steps
        for i, scale in enumerate(steps):
            try:
                return self.chat(role, build(scale), cum, run, phase, ctx_rounds)
            except ChatError as e:
                if e.context_overflow and i < len(steps) - 1:
                    log.warning("[!] 上下文超长，x%.1f 重试", steps[i + 1])
                    continue
                raise

    def _build_prompt(self, role_key, task, ctx, scale=1.0):
        limits = self.cfg.sanitize_token_limit
        max_ctx = self.cfg.llm.max_context_tokens

        def block(title, key):
            lim = max(100, int(limits.get(key, 4000) * scale))
            raw = ctx.get(key, "<未提供>")
            processed, _, _ = apply_injection_policy(raw, role_key, title)
            truncated = truncate_tokens(processed, lim)
            wrapped, _ = isolate_block(title, truncated)
            return [wrapped]

        parts = ["【原始需求】", task, "", ISOLATION_SYSTEM_NOTICE]
        if role_key == "developer":
            parts += ["", *block("架构师设计方案", "architect")]
        elif role_key == "auditor":
            parts += ["", *block("架构师设计方案", "architect"),
                      "", *block("开发者实现", "developer")]
        elif role_key == "optimizer":
            parts += ["", *block("架构师设计方案", "architect"),
                      "", *block("开发者实现", "developer"),
                      "", *block("安全审计结论", "auditor")]
        parts += ["", "请按你的职责输出，严格遵循格式要求。"]
        prompt = "\n".join(parts)

        for _ in range(3):
            if count_tokens(prompt) <= max_ctx:
                break
            scale *= 0.7
            parts = ["【原始需求】", task, "", ISOLATION_SYSTEM_NOTICE]
            if role_key == "developer":
                parts += ["", *block("架构师设计方案", "architect")]
            elif role_key == "auditor":
                parts += ["", *block("架构师设计方案", "architect"),
                          "", *block("开发者实现", "developer")]
            elif role_key == "optimizer":
                parts += ["", *block("架构师设计方案", "architect"),
                          "", *block("开发者实现", "developer"),
                          "", *block("安全审计结论", "auditor")]
            parts += ["", "请按你的职责输出，严格遵循格式要求。"]
            prompt = "\n".join(parts)

        if count_tokens(prompt) > max_ctx:
            prompt = truncate_tokens(prompt, max_ctx)
            log.warning("[ctx] 压缩后仍超限，硬截断到 %d tokens", max_ctx)
        return prompt

    def run_architect(self, task, cum, run):
        log.info(">>> 架构师")
        return self._call("architect", lambda s: [
            {"role": "system", "content": self.cfg.roles["architect"].system},
            {"role": "user", "content": self._build_prompt("architect", task, {}, s)},
        ], cum, run, "architect")

    def run_developer(self, task, ctx, cum, run, run_dir):
        log.info(">>> 开发者（多轮）")
        dev = os.path.join(run_dir, "developer")
        os.makedirs(dev, exist_ok=True)
        history, versions = [], []
        counter = [0]

        def save(tag, text):
            counter[0] += 1
            path = os.path.join(dev, f"{counter[0]:02d}_{tag}.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            versions.append({"step": counter[0], "tag": tag, "chars": len(text)})

        def build_msgs(scale):
            msgs = [
                {"role": "system", "content": self.cfg.roles["developer"].system},
                {"role": "user", "content": self._build_prompt("developer", task, ctx, scale)},
            ]
            for a, u in history:
                msgs.append({"role": "assistant", "content": (a if isinstance(a, str) and a.strip() else "（无历史实现）")})
                msgs.append({"role": "user", "content": (u if isinstance(u, str) and u.strip() else "（无追加要求）")})
            return msgs

        dev_text = self._call("developer", build_msgs, cum, run, "developer-r1")
        save("round_initial", dev_text)

        for i in range(self.cfg.flow.developer_clarify_rounds):
            qs = extract_clarifications(dev_text)
            if not qs:
                log.info("[clarify] 无澄清请求")
                break
            save(f"clarify_request_{i+1}", qs)

            def build_arch(scale):
                return [
                    {"role": "system", "content": self.cfg.roles["architect"].system},
                    {"role": "user", "content": self._build_prompt("architect", task, {}, scale)},
                    {"role": "assistant", "content": ctx.get("architect") or "（暂无架构师输出）"},
                    {"role": "user", "content": "开发者澄清请求：\n" + qs},
                ]
            try:
                clar = self._call("architect", build_arch, cum, run,
                                  f"architect-clarify-{i+1}")
            except ChatError as e:
                log.warning("[clarify] 架构师失败：%s", e)
                break
            save(f"architect_clarify_{i+1}", clar)
            ctx["architect"] = ctx.get("architect", "") + f"\n\n【补充 {i+1}】\n{clar}"
            history.append((dev_text, "架构师补充：\n" + clar +
                            "\n请给出最终完整实现，不再输出澄清段。"))
            dev_text = self._call("developer", build_msgs, cum, run,
                                  f"developer-clarify-{i+1}")
            save(f"round_after_clarify_{i+1}", dev_text)

        if self.cfg.flow.code_validate:
            for i in range(self.cfg.flow.code_validate_retries + 1):
                errs = validate_code(dev_text, self.cfg.flow.code_validate_merged)
                if not errs:
                    log.info("[validate] 通过")
                    break
                save(f"repair{i+1}_errors", "\n".join(errs))
                log.warning("[validate] %d 处问题", len(errs))
                alert(logging.WARNING, "[VALIDATE] developer %d", len(errs))
                if i >= self.cfg.flow.code_validate_retries:
                    break
                history.append((dev_text, "上一版存在以下问题：\n" + "\n".join(errs) +
                                "\n请修复后给出完整代码。"))
                try:
                    dev_text = self._call("developer", build_msgs, cum, run,
                                          f"developer-repair-{i+1}")
                    save(f"round_after_repair_{i+1}", dev_text)
                except ChatError as e:
                    log.warning("[validate] 修复失败：%s", e)
                    break
        return dev_text, versions

    def run_auditor(self, task, ctx, cum, run):
        log.info(">>> 审计员")
        return self._call("auditor", lambda s: [
            {"role": "system", "content": self.cfg.roles["auditor"].system},
            {"role": "user", "content": self._build_prompt("auditor", task, ctx, s)},
        ], cum, run, "auditor")

    def run_optimizer(self, task, ctx, cum, run):
        log.info(">>> 优化师")
        return self._call("optimizer", lambda s: [
            {"role": "system", "content": self.cfg.roles["optimizer"].system},
            {"role": "user", "content": self._build_prompt("optimizer", task, ctx, s)},
        ], cum, run, "optimizer")

    def run_iteration(self, task, ctx, opt, dev, cum, run, run_dir):
        need, pts = extract_iteration_decision(opt)
        if not need or self.cfg.flow.optimize_iterations <= 0:
            return None
        pts = pts or "（依据改进后的关键代码推断）"
        dev_dir = os.path.join(run_dir, "developer")
        os.makedirs(dev_dir, exist_ok=True)
        with open(os.path.join(dev_dir, "99_iteration_points.md"),
                  "w", encoding="utf-8") as f:
            f.write(pts)
        history = [(dev, "优化师要求：\n" + pts + "\n请给出最终完整实现。")]

        def build_msgs(scale):
            msgs = [
                {"role": "system", "content": self.cfg.roles["developer"].system},
                {"role": "user", "content": self._build_prompt("developer", task, ctx, scale)},
            ]
            for a, u in history:
                msgs.append({"role": "assistant", "content": (a if isinstance(a, str) and a.strip() else "（无历史实现）")})
                msgs.append({"role": "user", "content": (u if isinstance(u, str) and u.strip() else "（无追加要求）")})
            return msgs

        try:
            final = self._call("developer", build_msgs, cum, run,
                               "developer-iteration")
        except ChatError as e:
            log.warning("[iterate] %s", e)
            return None
        with open(os.path.join(dev_dir, "99_round_final.md"),
                  "w", encoding="utf-8") as f:
            f.write(final)
        return final


def _cfg_path():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in [os.path.join(here, "pipeline_config.yaml"),
              os.path.join(os.path.dirname(here), "pipeline_config.yaml"),
              "pipeline_config.yaml"]:
        if os.path.exists(c):
            return c
    return "pipeline_config.yaml"

def run_pipeline(task, out_dir=None, max_tokens=None):
    """bench 单任务入口: Config 来自 config 模块, ModelRouter 来自 router 模块"""
    import os, sys, tempfile
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from config import Config
    from router import ModelRouter
    from cli import build_client, Usage, load_config

    cfg = load_config(_cfg_path(), None)
    if max_tokens:
        try: cfg.llm.max_tokens = max_tokens
        except Exception: pass
    router = ModelRouter(
        premium_role="developer",
        premium_model=cfg.llm.premium_model,
        fallback_model=cfg.llm.fallback_model,
        premium_price=cfg.llm.premium_price,
        fallback_price=cfg.llm.fallback_price,
    )
    client = build_client(cfg)
    pipe = Pipeline(client, cfg, router, max_cost=cfg.max_cost)

    out_dir = out_dir or tempfile.mkdtemp(prefix="bench_")
    os.makedirs(out_dir, exist_ok=True)
    cum, run = Usage(), Usage()
    ctx = {}

    try:
        arch = ""
        if hasattr(pipe, "run_architect"):
            try:
                arch = pipe.run_architect(task, cum, run)
            except Exception as _e:
                log.warning("[pipeline] architect 失败: %s", _e)
        if not isinstance(arch, str):
            arch = ""
        if arch.strip():
            ctx["architect"] = arch

        dev = ""
        if hasattr(pipe, "run_developer"):
            try:
                dev = pipe.run_developer(task, ctx, cum, run, out_dir)
            except Exception as _e:
                log.warning("[pipeline] developer 失败: %s", _e)
        if not isinstance(dev, str):
            dev = ""
        if dev.strip():
            ctx["developer"] = dev

        aud = ""
        if hasattr(pipe, "run_auditor"):
            try:
                aud = pipe.run_auditor(task, ctx, cum, run)
            except Exception as _e:
                log.warning("[pipeline] auditor 失败: %s", _e)
        if not isinstance(aud, str):
            aud = ""
        if aud.strip():
            ctx["auditor"] = aud

        opt = ""
        if hasattr(pipe, "run_optimizer"):
            try:
                opt = pipe.run_optimizer(task, ctx, cum, run)
            except Exception as _e:
                log.warning("[pipeline] optimizer 失败: %s", _e)
        if not isinstance(opt, str):
            opt = ""

        if hasattr(pipe, "run_iteration"):
            opt_prompt = opt if opt.strip() else "请基于现有代码继续完善，修复边界问题并补充测试用例。"
            try:
                pipe.run_iteration(task, ctx, opt_prompt, dev or "（尚无前序实现）", cum, run, out_dir)
            except Exception as _e:
                log.warning("[pipeline] iteration 失败: %s", _e)
    except Exception as e:
        return {"status": "error", "error": str(e), "out_dir": out_dir,
                "usage": {"total_tokens": getattr(cum, "total", getattr(cum, "total_tokens", 0)),
                          "total": getattr(cum, "total", 0)}}

    return {"status": "ok", "out_dir": out_dir,
            "usage": {"total_tokens": getattr(cum, "total", getattr(cum, "total_tokens", 0)),
                      "total": getattr(cum, "total", 0)}}
