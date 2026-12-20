"""
loader.py —— 配置加载：YAML + 环境变量 + CLI 覆盖

为什么存在：
    四层配置合并（CLI > ENV > YAML > 默认），做白名单校验与类型强转。
    config.py 只放 dataclass，本文件负责所有解析和校验。

三条规则：
    1. 未知字段报错退出（不静默忽略）。
    2. 优先级：CLI > 环境变量 > YAML > dataclass 默认值。
    3. 类型转换失败报错，指出字段名、期望类型、实际值。
"""
from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import asdict
from typing import Any, Dict, Optional

import yaml

from config import (
    Config, LLMConfig, RoleConfig, FlowConfig,
    ORDER, ROLE_TITLES, default_config, DEFAULT_SYSTEMS, DEFAULT_TEMPS,
)
from pricing import ModelPrice

log = logging.getLogger("pipeline.loader")


class ConfigError(RuntimeError):
    pass


_SECTION_FIELDS: Dict[str, set] = {
    "llm": {f.name for f in dataclasses.fields(LLMConfig)},
    "flow": {f.name for f in dataclasses.fields(FlowConfig)},
    "sanitize_token_limit": {"architect", "developer", "auditor"},
    "dry_run_output_ratio": {"architect", "developer", "auditor", "optimizer"},
    "roles": set(ORDER),
}

_ENV_MAP: Dict[str, str] = {
    "GLM_LLM_PREMIUM_MODEL": "llm.premium_model",
    "GLM_LLM_FALLBACK_MODEL": "llm.fallback_model",
    "GLM_LLM_PREMIUM_ROLE": "llm.premium_role",
    "GLM_LLM_BASE_URL": "llm.base_url",
    "GLM_LLM_PROVIDER": "llm.provider",
    "GLM_LLM_MAX_RETRY": "llm.max_retry",
    "GLM_LLM_RETRY_BASE": "llm.retry_base",
    "GLM_LLM_MAX_TOKENS": "llm.max_tokens",
    "GLM_LLM_THINKING": "llm.thinking",
    "GLM_LLM_MAX_CONTEXT_TOKENS": "llm.max_context_tokens",
    "GLM_LLM_BUDGET_WARN_RATIO": "llm.budget_warn_ratio",
    "GLM_LLM_FALLBACK_PROBE_INTERVAL": "llm.fallback_probe_interval",
    "GLM_FLOW_DEVELOPER_CLARIFY_ROUNDS": "flow.developer_clarify_rounds",
    "GLM_FLOW_OPTIMIZE_ITERATIONS": "flow.optimize_iterations",
    "GLM_FLOW_CODE_VALIDATE": "flow.code_validate",
    "GLM_FLOW_CODE_VALIDATE_MERGED": "flow.code_validate_merged",
}

_MODELS_KEY_MAP = {
    "premium": "premium_model",
    "fallback": "fallback_model",
    "premium_role": "premium_role",
    "base_url": "base_url",
    "provider": "provider",
}


def _coerce(value: Any, expected: type, field_path: str) -> Any:
    if value is None:
        return None
    if expected is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            if value.lower() in ("true", "1", "yes"):
                return True
            if value.lower() in ("false", "0", "no"):
                return False
        raise ConfigError(
            f"字段 {field_path} 期望 bool，实际值 {value!r}（{type(value).__name__}）")
    if expected is int:
        try:
            return int(value)
        except (TypeError, ValueError):
            raise ConfigError(
                f"字段 {field_path} 期望 int，实际值 {value!r}（{type(value).__name__}）")
    if expected is float:
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ConfigError(
                f"字段 {field_path} 期望 float，实际值 {value!r}（{type(value).__name__}）")
    if expected is str:
        if isinstance(value, str):
            return value
        raise ConfigError(
            f"字段 {field_path} 期望 str，实际值 {value!r}（{type(value).__name__}）")
    return value


def _validate_keys(data: Dict[str, Any], section: str, source: str) -> None:
    if not isinstance(data, dict):
        raise ConfigError(f"{source} 的 {section} 段不是 dict")
    allowed = _SECTION_FIELDS.get(section)
    if not allowed:
        return
    for k in data.keys():
        if k not in allowed:
            raise ConfigError(
                f"{source} 的 {section}.{k} 是未知字段（合法字段：{sorted(allowed)}）")


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _config_to_dict(cfg: Config) -> dict:
    return {
        "llm": {k: v for k, v in asdict(cfg.llm).items()
                if k not in ("premium_price", "fallback_price")}
              | {"premium_price": cfg.llm.premium_price,
                 "fallback_price": cfg.llm.fallback_price},
        "roles": {k: asdict(v) for k, v in cfg.roles.items()},
        "flow": {**asdict(cfg.flow),
                 "context_scale_steps": list(cfg.flow.context_scale_steps)},
        "sanitize_token_limit": dict(cfg.sanitize_token_limit),
        "dry_run_output_ratio": dict(cfg.dry_run_output_ratio),
        "max_cost": cfg.max_cost,
        "keep_runs": cfg.keep_runs,
    }


def _read_yaml(path: str) -> dict:
    if not os.path.exists(path):
        log.warning("配置文件 %s 不存在，使用默认值", path)
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except Exception as e:
        raise ConfigError(f"YAML 解析失败：{e}") from e
    if not isinstance(data, dict):
        raise ConfigError("YAML 根节点不是 dict")

    if "models" in data:
        models = data.pop("models") or {}
        llm_section = data.setdefault("llm", {})
        for k, v in models.items():
            target = _MODELS_KEY_MAP.get(k)
            if target:
                llm_section.setdefault(target, v)
            else:
                raise ConfigError(f"YAML models.{k} 是未知字段")

    for section in ("llm", "flow", "sanitize_token_limit",
                    "dry_run_output_ratio", "roles"):
        if section in data:
            _validate_keys(data[section], section, "YAML")

    return data


def _read_env() -> dict:
    out: dict = {}
    for env_key, path in _ENV_MAP.items():
        val = os.getenv(env_key)
        if val is None:
            continue
        section, field = path.split(".", 1)
        out.setdefault(section, {})[field] = val
    return out


def _cli_to_dict(args) -> dict:
    d: dict = {}
    llm = {}
    if getattr(args, "max_tokens", None) is not None:
        llm["max_tokens"] = args.max_tokens
    if getattr(args, "thinking", None) is not None:
        llm["thinking"] = args.thinking
    if getattr(args, "premium_role", None) is not None:
        llm["premium_role"] = None if args.premium_role.lower() == "none" \
            else args.premium_role
    if getattr(args, "no_fallback", False):
        llm["fallback_probe_interval"] = 0
    if llm:
        d["llm"] = llm

    flow = {}
    if getattr(args, "no_clarify", False):
        flow["developer_clarify_rounds"] = 0
    if getattr(args, "no_validate", False):
        flow["code_validate"] = False
    if getattr(args, "no_iterate", False):
        flow["optimize_iterations"] = 0
    if flow:
        d["flow"] = flow

    if getattr(args, "max_cost", None) is not None:
        d["max_cost"] = args.max_cost
    if getattr(args, "keep_runs", None):
        d["keep_runs"] = args.keep_runs
    return d


def _dict_to_config(data: dict) -> Config:
    llm_raw = data.get("llm") or {}
    llm_default = LLMConfig()
    llm_kwargs = {}
    for f in dataclasses.fields(LLMConfig):
        name = f.name
        if name in ("premium_price", "fallback_price"):
            continue
        raw = llm_raw.get(name, getattr(llm_default, name))
        if name == "premium_role":
            if raw is None or (isinstance(raw, str) and raw.lower() in ("none", "")):
                llm_kwargs[name] = None
            else:
                llm_kwargs[name] = str(raw)
        elif getattr(llm_default, name) is None:
            llm_kwargs[name] = raw
        else:
            expected = type(getattr(llm_default, name))
            llm_kwargs[name] = _coerce(raw, expected, f"llm.{name}")

    def _price(raw, default: ModelPrice) -> ModelPrice:
        if raw is None:
            return default
        if isinstance(raw, ModelPrice):
            return raw
        if isinstance(raw, dict):
            return ModelPrice(
                input_per_k=_coerce(raw.get("input_per_k", default.input_per_k),
                                    float, "price.input_per_k"),
                output_per_k=_coerce(raw.get("output_per_k", default.output_per_k),
                                     float, "price.output_per_k"),
                thinking_per_k=_coerce(raw.get("thinking_per_k", default.thinking_per_k),
                                       float, "price.thinking_per_k"),
            )
        raise ConfigError(f"price 字段期望 dict，实际 {type(raw).__name__}")

    llm_kwargs["premium_price"] = _price(
        llm_raw.get("premium_price"), llm_default.premium_price)
    llm_kwargs["fallback_price"] = _price(
        llm_raw.get("fallback_price"), llm_default.fallback_price)
    llm = LLMConfig(**llm_kwargs)

    flow_raw = data.get("flow") or {}
    flow_default = FlowConfig()
    flow_kwargs = {}
    for f in dataclasses.fields(FlowConfig):
        name = f.name
        raw = flow_raw.get(name, getattr(flow_default, name))
        if name == "context_scale_steps":
            if not isinstance(raw, (list, tuple)):
                raise ConfigError(f"flow.context_scale_steps 期望 list，实际 {type(raw).__name__}")
            flow_kwargs[name] = tuple(float(x) for x in raw)
        else:
            flow_kwargs[name] = _coerce(raw, type(getattr(flow_default, name)),
                                        f"flow.{name}")
    flow = FlowConfig(**flow_kwargs)

    roles_raw = data.get("roles") or {}
    roles = {}
    for k in ORDER:
        r = roles_raw.get(k) or {}
        base = RoleConfig(k, ROLE_TITLES[k], "", 0.6)
        roles[k] = RoleConfig(
            name=k,
            title=_coerce(r.get("title", base.title), str, f"roles.{k}.title"),
            system=_coerce(r.get("system", base.system), str, f"roles.{k}.system"),
            temperature=_coerce(r.get("temperature", base.temperature),
                                float, f"roles.{k}.temperature"),
        )
        if not roles[k].system.strip():
            roles[k] = RoleConfig(k, ROLE_TITLES[k], DEFAULT_SYSTEMS[k], DEFAULT_TEMPS[k])

    stl_raw = data.get("sanitize_token_limit") or {}
    stl = {}
    for k in ("architect", "developer", "auditor"):
        stl[k] = _coerce(stl_raw.get(k, 4000), int, f"sanitize_token_limit.{k}")

    drr_raw = data.get("dry_run_output_ratio") or {}
    drr = {}
    for k in ORDER:
        drr[k] = _coerce(drr_raw.get(k, 0.5), float, f"dry_run_output_ratio.{k}")

    return Config(
        llm=llm, roles=roles, flow=flow,
        sanitize_token_limit=stl, dry_run_output_ratio=drr,
        max_cost=data.get("max_cost"),
        keep_runs=int(data.get("keep_runs", 0) or 0),
    )


def load_config(yaml_path: Optional[str], args) -> Config:
    base = _config_to_dict(default_config())
    yaml_data = _read_yaml(yaml_path) if yaml_path else {}
    env_data = _read_env()
    cli_data = _cli_to_dict(args)

    merged = _deep_merge(base, yaml_data)
    merged = _deep_merge(merged, env_data)
    merged = _deep_merge(merged, cli_data)

    return _dict_to_config(merged)
