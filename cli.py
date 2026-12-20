"""
cli.py —— 命令行入口，含 validate_only 与 --force-zero-price

为什么存在：
    参数解析、配置加载、日志初始化、流水线执行、结果落盘、退出码。
    --force-zero-price 必须在此层显式处理：价格全 0 时默认报错，
    只有显式传了才放行。

改动会影响什么：
    - 新增 CLI 参数 → loader._cli_to_dict 要同步
    - validate_only 的检查项 → 启动前拦截能力
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import shutil
import sys
from datetime import datetime

import httpx
from dotenv import load_dotenv
from openai import OpenAI

from config import Config, ORDER, ROLE_TITLES, DEPS
from loader import load_config, ConfigError
from logging_setup import init_logging
from pricing import (
    get_provider_prices, detect_provider_mismatch,
    validate_price_config, warn_if_inferred_threshold,
)
from router import ModelRouter
from usage import Usage

load_dotenv()

__version__ = "8.0.0"
log = logging.getLogger("pipeline.cli")


def build_client(cfg):
    key = os.getenv("ZHIPU_API_KEY", "").strip()
    if not key or "你的" in key:
        raise RuntimeError("未配置 ZHIPU_API_KEY，请在 .env 填写")
    timeout = httpx.Timeout(connect=10.0, read=cfg.llm.timeout,
                            write=30.0, pool=10.0)
    limits = httpx.Limits(max_connections=4, max_keepalive_connections=2,
                          keepalive_expiry=30)
    http_client = httpx.Client(timeout=timeout, limits=limits)
    return OpenAI(api_key=key, base_url=cfg.llm.base_url,
                  timeout=timeout, http_client=http_client)


def load_json(p: str) -> dict:
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_state(out_dir, task, outputs, cum, run, router):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "task.txt"), "w", encoding="utf-8") as f:
        f.write(task)
    for k, e in outputs.items():
        if not isinstance(e, dict):
            continue
        if e.get("status") == "ok":
            with open(os.path.join(out_dir, f"{k}.md"), "w", encoding="utf-8") as f:
                f.write(e["text"])
        elif e.get("status") == "failed":
            with open(os.path.join(out_dir, f"{k}.error.txt"), "w", encoding="utf-8") as f:
                f.write(e.get("error", ""))
    with open(os.path.join(out_dir, "outputs.json"), "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "usage.json"), "w", encoding="utf-8") as f:
        json.dump({"this_run": run.summary(), "cumulative": cum.summary()},
                  f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "routing.json"), "w", encoding="utf-8") as f:
        json.dump(router.to_dict(), f, ensure_ascii=False, indent=2)


def export_csv(out_dir):
    src = os.path.join(out_dir, "cost_audit.log")
    dst = os.path.join(out_dir, "cost_audit.csv")
    if not os.path.exists(src):
        return
    try:
        with open(src, encoding="utf-8") as fin, \
             open(dst, "w", encoding="utf-8-sig", newline="") as fout:
            w = csv.writer(fout)
            for line in fin:
                w.writerow(line.rstrip("\n").split("\t"))
        log.info("CSV：%s", dst)
    except Exception as e:
        log.warning("CSV 失败：%s", e)


def export_cost_summary(out_dir, cum: Usage):
    path = os.path.join(out_dir, "cost_summary.csv")
    try:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dimension", "key", "calls", "failed_calls",
                        "prompt_tokens", "completion_tokens", "thinking_tokens",
                        "total_tokens", "cost_yuan", "elapsed_sec",
                        "avg_cost_per_call", "avg_tokens_per_call"])
            for dim, data in (("role", cum.per_role), ("model", cum.per_model),
                              ("phase", cum.per_phase)):
                for k, st in data.items():
                    calls = st["calls"] or 1
                    w.writerow([dim, k, st["calls"], st["failed_calls"],
                                st["prompt_tokens"], st["completion_tokens"],
                                st["thinking_tokens"], st["total_tokens"],
                                f"{st['cost']:.6f}", f"{st['elapsed_sec']:.1f}",
                                f"{st['cost']/calls:.6f}",
                                f"{st['total_tokens']/calls:.1f}"])
        log.info("Cost summary：%s", path)
    except Exception as e:
        log.warning("Cost summary 失败：%s", e)


def export_metrics(out_dir, cum: Usage, router):
    lines = []

    def _m(name, value, labels=None):
        lab = ("{" + ",".join(f'{k}="{v}"' for k, v in labels.items()) + "}") if labels else ""
        lines.append(f"{name}{lab} {value}")

    _m("glm_pipeline_total_tokens", cum.total)
    _m("glm_pipeline_total_cost_yuan", cum.cost)
    _m("glm_pipeline_calls", cum.calls)
    _m("glm_pipeline_failed_calls", cum.failed_calls)
    _m("glm_pipeline_elapsed_seconds", cum.seconds)
    _m("glm_pipeline_fallback_active", 1 if router.fallback_activated else 0)
    for model, st in cum.per_model.items():
        _m("glm_pipeline_model_tokens", st["total_tokens"], {"model": model})
        _m("glm_pipeline_model_cost_yuan", st["cost"], {"model": model})
    with open(os.path.join(out_dir, "metrics.prom"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log.info("Metrics：metrics.prom")


def write_final_report(task, outputs, us, path):
    lines = ["# 最终报告", "", "## 需求", "", task, ""]
    for k in ORDER:
        e = outputs.get(k, {"status": "missing"})
        lines += [f"## {ROLE_TITLES[k]}", ""]
        s = e.get("status") if isinstance(e, dict) else "missing"
        if s == "ok":
            lines.append(e["text"])
        elif s == "failed":
            lines.append(f"> **失败**：{e.get('error')}")
        elif s == "skipped":
            lines.append(f"> **跳过**：{e.get('deps')}")
        lines.append("")
    if outputs.get("developer_final", {}).get("status") == "ok":
        lines += ["## 开发者最终迭代版本", "", outputs["developer_final"]["text"], ""]
    lines += ["## 用量与成本", "",
              f"- 调用：{us.get('calls', 0)}（失败 {us.get('failed_calls', 0)}）",
              f"- Token：{us.get('total_tokens', 0)}"
              f"（p {us.get('prompt_tokens', 0)} / c {us.get('completion_tokens', 0)}"
              f" / th {us.get('thinking_tokens', 0)}）",
              f"- 费用：{us.get('cost', 0):.4f} 元",
              f"- 耗时 p50/p95/p99："
              f"{us.get('duration_p50', 0)}/{us.get('duration_p95', 0)}/"
              f"{us.get('duration_p99', 0)}s", ""]
    for m, s in (us.get("per_model") or {}).items():
        lines.append(f"- {m}: {s.get('total_tokens', 0)}t / "
                     f"{s.get('calls', 0)} 次 / {s.get('cost', 0):.4f} 元")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def cleanup_runs(keep: int, root: str = "runs", dry: bool = False):
    if keep <= 0 or not os.path.isdir(root):
        return
    pat = re.compile(r"^\d{8}_\d{6}(_\d{6})?$")
    dirs = sorted([d for d in os.listdir(root)
                   if os.path.isdir(os.path.join(root, d)) and pat.match(d)],
                  reverse=True)
    targets = dirs[keep:]
    if not targets:
        return
    if dry:
        print(f"[keep-runs dry-run] 将处理 {len(targets)} 个：")
        for d in targets:
            print(f"  {d}")
        return
    for d in targets:
        p = os.path.join(root, d)
        try:
            shutil.rmtree(p)
            log.info("删除：%s", d)
        except Exception as e:
            log.warning("清理 %s 失败：%s", d, e)


DEFAULT_TASK = """用 Python 写一个命令行待办事项工具 todo.py：
1. add/list/done/delete
2. JSON 持久化
3. 输入校验与错误提示
4. 单元测试"""


def validate_only(cfg: Config, router: ModelRouter,
                  force_zero_price: bool) -> int:
    errors = []
    warnings = []

    try:
        build_client(cfg)
        print("✓ API Key")
    except Exception as e:
        errors.append(str(e))

    if cfg.llm.premium_role and cfg.llm.premium_role not in ORDER:
        errors.append(f"premium_role={cfg.llm.premium_role} 非法")

    if cfg.llm.thinking not in ("auto", "enabled", "disabled"):
        errors.append(f"thinking={cfg.llm.thinking} 非法")

    steps = cfg.flow.context_scale_steps
    if not steps or any(not (0 < s <= 1) for s in steps):
        errors.append(f"context_scale_steps={steps} 须 ∈(0,1]")
    elif any(steps[i] <= steps[i + 1] for i in range(len(steps) - 1)):
        errors.append(f"context_scale_steps={steps} 须严格递减")

    for k in ORDER:
        if not cfg.roles[k].system.strip():
            errors.append(f"角色 {k} 的 system 为空")

    pp = get_provider_prices(cfg.llm.provider)
    premium_price = pp.get(cfg.llm.premium_model, cfg.llm.premium_price)
    fallback_price = pp.get(cfg.llm.fallback_model, cfg.llm.fallback_price)

    ok, msg = validate_price_config(premium_price, fallback_price,
                                    force_zero_price=force_zero_price)
    if not ok:
        errors.append(msg)

    if router.no_fallback and cfg.llm.fallback_probe_interval > 0:
        warnings.append("no_fallback=True 但 probe_interval>0，试探不会触发")
    if not cfg.flow.code_validate and cfg.flow.code_validate_merged:
        warnings.append("code_validate=False 但 code_validate_merged=True，后者无效")

    if detect_provider_mismatch(cfg.llm.provider, cfg.llm.base_url):
        warnings.append(
            f"声明 provider={cfg.llm.provider} 但 base_url 非官方域名，"
            f"PROVIDER_PRICES 价格表可能不适用，成本统计可能为 0。请确认。")

    max_sanitize = max(cfg.sanitize_token_limit.values())
    if max_sanitize > cfg.llm.max_context_tokens:
        errors.append(
            f"sanitize_token_limit 最大值 {max_sanitize} > "
            f"max_context_tokens {cfg.llm.max_context_tokens}")

    if cfg.max_cost is not None and cfg.max_cost < 0:
        errors.append("max_cost 为负")
    if not (0 < cfg.llm.budget_warn_ratio <= 1):
        errors.append("budget_warn_ratio 须 ∈(0,1]")

    for name, pr in (("premium_price", premium_price),
                     ("fallback_price", fallback_price)):
        if pr.output_per_k < pr.input_per_k:
            warnings.append(f"{name} 输出价低于输入价，请确认")

    warn_if_inferred_threshold(cfg.llm.output_segment_threshold_tokens)

    for w in warnings:
        print(f"  ⚠ {w}")

    if errors:
        print("\n配置错误：")
        for e in errors:
            print(f"  ✗ {e}")
        return 1
    print("✓ 配置校验通过")
    return 0


def dry_run(task, cfg, router, out_dir):
    from pipeline import count_tokens
    from guards import ISOLATION_SYSTEM_NOTICE

    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'=' * 56}\nDry-run\n{'=' * 56}")
    tmin = tmax = 0.0
    for k in ORDER:
        prompt = task + "\n" + ISOLATION_SYSTEM_NOTICE + "\n" + \
                 "\n".join(f"<<<UNTRUSTED_{d}_xxxxxx>>>\n<{d} 占位>\n<<<END_{d}_xxxxxx>>>"
                           for d in DEPS[k])
        pt = count_tokens(prompt)
        model = router.model_for(k)
        pr = router.price_for(model)
        in_cost = pt / 1000 * pr.input_per_k
        ratio = cfg.dry_run_output_ratio.get(k, 0.5)
        out_tok = int(cfg.llm.max_tokens * ratio)
        out_cost = out_tok / 1000 * pr.output_per_k
        c = in_cost + out_cost
        tmin += in_cost + out_tok * 0.5 / 1000 * pr.output_per_k
        tmax += c
        print(f"  {k:<10} {model:<18} prompt≈{pt:>5}t  "
              f"est_out≈{out_tok:>5}t  ≈{c:.4f} 元")
    print(f"\n  合计 ≈ {tmin:.4f} ~ {tmax:.4f} 元\n")
    return 0


def execute(task, cfg, router, out_dir, resume_outputs, *,
            force=False, strict=False):
    from pipeline import Pipeline, ChatError
    client = build_client(cfg)
    pipe = Pipeline(client, cfg, router, max_cost=cfg.max_cost)

    cum = Usage()
    run = Usage()
    outputs, ctx, failed = {}, {}, set()

    if not force:
        hist = load_json(os.path.join(out_dir, "usage.json"))
        snap = hist.get("cumulative") or {}
        if snap:
            cum.merge(snap)
            log.info("resume 合并累计用量：%d tokens", snap.get("total_tokens", 0))
    if resume_outputs and not force:
        for k, e in resume_outputs.items():
            if k not in ORDER or not isinstance(e, dict):
                continue
            if e.get("status") == "ok":
                ctx[k] = e["text"]
                outputs[k] = e
                log.info("resume 复用 %s", k)

    def _save():
        save_state(out_dir, task, outputs, cum, run, router)

    def _ok(k):
        return isinstance(outputs.get(k), dict) and outputs[k].get("status") == "ok"

    if "architect" not in outputs:
        try:
            log.info(">>> 架构师 开始")
            r = pipe.run_architect(task, cum, run)
            ctx["architect"] = r
            outputs["architect"] = {"status": "ok", "text": r, "chars": len(r)}
        except ChatError as e:
            log.error("[x] 架构师：%s", e)
            outputs["architect"] = {"status": "failed", "error": str(e)}
            failed.add("architect")
            if strict:
                raise
        _save()

    if "developer" not in outputs:
        if "architect" in failed:
            outputs["developer"] = {"status": "skipped", "deps": ["architect"]}
            failed.add("developer")
        else:
            try:
                log.info(">>> 开发者 开始")
                dev, vers = pipe.run_developer(task, ctx, cum, run, out_dir)
                ctx["developer"] = dev
                outputs["developer"] = {"status": "ok", "text": dev,
                                        "chars": len(dev), "versions": vers}
            except ChatError as e:
                log.error("[x] 开发者：%s", e)
                outputs["developer"] = {"status": "failed", "error": str(e)}
                failed.add("developer")
                if strict:
                    raise
        _save()

    if "auditor" not in outputs:
        if "developer" in failed:
            outputs["auditor"] = {"status": "skipped", "deps": ["developer"]}
            failed.add("auditor")
        else:
            try:
                log.info(">>> 审计员 开始")
                a = pipe.run_auditor(task, ctx, cum, run)
                ctx["auditor"] = a
                outputs["auditor"] = {"status": "ok", "text": a, "chars": len(a)}
            except ChatError as e:
                log.error("[x] 审计员：%s", e)
                outputs["auditor"] = {"status": "failed", "error": str(e)}
                failed.add("auditor")
                if strict:
                    raise
        _save()

    if "optimizer" not in outputs:
        miss = [d for d in DEPS["optimizer"] if d in failed]
        if miss:
            outputs["optimizer"] = {"status": "skipped", "deps": miss}
            failed.add("optimizer")
        else:
            try:
                log.info(">>> 优化师 开始")
                o = pipe.run_optimizer(task, ctx, cum, run)
                ctx["optimizer"] = o
                outputs["optimizer"] = {"status": "ok", "text": o, "chars": len(o)}
            except ChatError as e:
                log.error("[x] 优化师：%s", e)
                outputs["optimizer"] = {"status": "failed", "error": str(e)}
                failed.add("optimizer")
                if strict:
                    raise
        _save()

    if (cfg.flow.optimize_iterations > 0 and _ok("optimizer") and _ok("developer")):
        try:
            f = pipe.run_iteration(task, ctx, outputs["optimizer"]["text"],
                                   outputs["developer"]["text"],
                                   cum, run, out_dir)
            if f:
                outputs["developer_final"] = {"status": "ok", "text": f,
                                              "chars": len(f)}
        except ChatError as e:
            log.warning("[iterate] %s", e)
        _save()

    return outputs, cum, run


def print_summary(run: Usage, cum: Usage, out_dir: str):
    r, c = run.summary(), cum.summary()
    print("\n" + "=" * 52)
    print("运行消耗汇总")
    print("-" * 52)
    print(f"本次：{r['calls']} 次 / {r['total_tokens']} token / {r['cost']:.4f} 元")
    print(f"累计：{c['calls']} 次 / {c['total_tokens']} token / {c['cost']:.4f} 元")
    print(f"  prompt={c['prompt_tokens']}  completion={c['completion_tokens']}"
          f"  thinking={c['thinking_tokens']}")
    print(f"  耗时 p50/p95/p99：{c['duration_p50']}/{c['duration_p95']}/"
          f"{c['duration_p99']}s")
    print("\n分模型（累计）：")
    for m, s in c["per_model"].items():
        print(f"  {m:<20} {s['total_tokens']:>8}t / {s['calls']:>3} 次"
              f" / {s['cost']:.4f} 元")
    print("\n分阶段（累计）：")
    for ph, s in c["per_phase"].items():
        print(f"  {ph:<28} {s['total_tokens']:>8}t / {s['cost']:.4f} 元")
    print(f"\n产物：{os.path.abspath(out_dir)}")
    print("=" * 52)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=f"GLM 混合角色流水线 v{__version__}",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--config", default="pipeline_config.yaml")
    ap.add_argument("--task")
    ap.add_argument("--task-file")
    ap.add_argument("--resume")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-dir")
    ap.add_argument("--premium-role")
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--thinking", choices=["auto", "enabled", "disabled"])
    ap.add_argument("--max-cost", type=float)
    ap.add_argument("--strict-mode", action="store_true")
    ap.add_argument("--keep-runs", type=int, default=0)
    ap.add_argument("--keep-runs-root", default="runs")
    ap.add_argument("--keep-runs-dry-run", action="store_true")
    ap.add_argument("--no-clarify", action="store_true")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--no-iterate", action="store_true")
    ap.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--print-config", action="store_true")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--export-csv", action="store_true")
    ap.add_argument("--export-metrics", action="store_true")
    ap.add_argument("--force-zero-price", action="store_true",
                    help="显式允许 fallback_price 三项全为 0")
    args = ap.parse_args(argv)

    level = logging.WARNING if args.quiet else logging.INFO
    if args.log_level:
        level = getattr(logging, args.log_level)

    try:
        cfg = load_config(args.config, args)
    except ConfigError as e:
        print(f"[x] 配置错误：{e}", file=sys.stderr)
        return 2

    if args.resume:
        out_dir = args.resume
        init_logging(out_dir, cfg, level)
        prev_outputs = load_json(os.path.join(out_dir, "outputs.json"))
        routing_hist = load_json(os.path.join(out_dir, "routing.json"))
        task = ""
        tp = os.path.join(out_dir, "task.txt")
        if os.path.exists(tp):
            with open(tp, encoding="utf-8") as f:
                task = f.read().strip()
    else:
        out_dir = args.out_dir or os.path.join(
            "runs", datetime.now().strftime("%Y%m%d_%H%M%S"))
        if not (args.print_config or args.validate_only):
            init_logging(out_dir, cfg, level)
        prev_outputs = None
        routing_hist = {}
        task = ""
        if args.task_file:
            with open(args.task_file, encoding="utf-8") as f:
                task = f.read().strip()
        elif args.task:
            task = args.task.strip()
        elif not (args.print_config or args.validate_only):
            task = DEFAULT_TASK

    router = ModelRouter.from_dict(
        routing_hist if routing_hist else {},
        cfg.llm, args.no_fallback)
    if routing_hist.get("fallback_activated"):
        log.info("resume：沿用降级状态（%s）", routing_hist.get("fallback_reason"))

    if args.print_config:
        print(json.dumps({
            "version": __version__,
            "routing": {k: router.model_for(k) for k in ORDER},
            "llm": {
                "provider": cfg.llm.provider,
                "premium_model": cfg.llm.premium_model,
                "fallback_model": cfg.llm.fallback_model,
                "premium_role": cfg.llm.premium_role,
                "max_context_tokens": cfg.llm.max_context_tokens,
                "input_segment_threshold_tokens": cfg.llm.input_segment_threshold_tokens,
                "output_segment_threshold_tokens": cfg.llm.output_segment_threshold_tokens,
            },
            "flow": {
                "developer_clarify_rounds": cfg.flow.developer_clarify_rounds,
                "code_validate": cfg.flow.code_validate,
                "optimize_iterations": cfg.flow.optimize_iterations,
            },
        }, ensure_ascii=False, indent=2))
        return 0

    if args.validate_only:
        return validate_only(cfg, router, args.force_zero_price)

    if args.dry_run:
        return dry_run(task, cfg, router, out_dir)

    if not task:
        log.error("任务为空")
        return 1

    pp = get_provider_prices(cfg.llm.provider)
    pp_premium = pp.get(cfg.llm.premium_model, cfg.llm.premium_price)
    pp_fallback = pp.get(cfg.llm.fallback_model, cfg.llm.fallback_price)
    ok, msg = validate_price_config(pp_premium, pp_fallback,
                                    force_zero_price=args.force_zero_price)
    if not ok:
        log.warning("[PRICE] %s（主流程继续，成本统计会为 0）", msg)

    log.info("=" * 60)
    for k in ORDER:
        log.info("  %-10s -> %s", k, router.model_for(k))
    log.info("  预算：%s 元  warn=%.0f%%",
             cfg.max_cost or "无", cfg.llm.budget_warn_ratio * 100)
    log.info("=" * 60)

    try:
        outputs, cum, run = execute(
            task, cfg, router, out_dir, prev_outputs,
            force=args.force, strict=args.strict_mode)
    except Exception as e:
        log.error("[x] 流水线中止：%s", e)
        return 1

    write_final_report(task, outputs, cum.summary(),
                       os.path.join(out_dir, "final_report.md"))
    if args.export_csv:
        export_csv(out_dir)
    export_cost_summary(out_dir, cum)
    if args.export_metrics:
        export_metrics(out_dir, cum, router)
    cleanup_runs(cfg.keep_runs, args.keep_runs_root,
                 dry=args.keep_runs_dry_run)

    print_summary(run, cum, out_dir)

    st = {k: (v.get("status") if isinstance(v, dict) else None)
          for k, v in outputs.items() if k in ORDER}
    ok = sum(1 for s in st.values() if s == "ok")
    if args.strict_mode and ok < len(ORDER):
        return 1
    if ok == len(ORDER):
        return 0
    if ok == 0:
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
