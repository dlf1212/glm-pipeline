"""
config.py —— 配置数据结构与默认值，不含加载逻辑

为什么存在：
    dataclass 和默认常量集中于此，其他模块从这里 import 类型，避免循环依赖。
    加载逻辑在 loader.py，这样 config.py 可零依赖导入，方便测试。

改动会影响什么：
    - 加/删字段 → loader.py 的映射、cli.py 的覆盖要同步
    - 改默认值 → 未显式配置的运行行为变化
    - 本文件只 import pricing.ModelPrice（纯数据类）。

当前默认：全部角色走 glm-4.7-flash（免费）。
切回 4.7：改 premium_model="glm-4.7"、premium_role="developer"。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from pricing import (
    ModelPrice,
    DEFAULT_INPUT_SEGMENT_THRESHOLD,
    DEFAULT_OUTPUT_SEGMENT_THRESHOLD,
)


@dataclass
class LLMConfig:
    premium_model: str = "glm-4.7-flash"
    fallback_model: str = "glm-4-flash"
    premium_role: Optional[str] = None
    base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    provider: str = "zhipu"

    max_retry: int = 5
    retry_base: float = 15.0
    max_retry_total_timeout: float = 600.0
    timeout: float = 180.0
    max_tokens: int = 8000
    max_output_chars: int = 100_000
    max_context_tokens: int = 200_000

    default_temperature: float = 0.6
    thinking: str = "disabled"

    fallback_probe_interval: int = 0
    fallback_recover_success_count: int = 2
    fallback_cooldown_seconds: float = 60.0
    cooldown_max_seconds: float = 600.0
    probe_daily_limit: int = 50
    probe_cost_limit: float = 0.01
    probe_max_interval: int = 300

    failed_call_cost_ratio: float = 0.0
    budget_warn_ratio: float = 0.8

    log_max_bytes: int = 10 * 1024 * 1024
    log_backup_count: int = 5
    consecutive_fail_alert: int = 3

    input_segment_threshold_tokens: int = DEFAULT_INPUT_SEGMENT_THRESHOLD
    output_segment_threshold_tokens: int = DEFAULT_OUTPUT_SEGMENT_THRESHOLD

    premium_price: ModelPrice = field(default_factory=lambda: ModelPrice(
        0.002, 0.008, 0.008))
    fallback_price: ModelPrice = field(default_factory=lambda: ModelPrice(
        0.0, 0.0, 0.0))


@dataclass
class RoleConfig:
    name: str
    title: str
    system: str
    temperature: float = 0.6


@dataclass
class FlowConfig:
    developer_clarify_rounds: int = 1
    code_validate: bool = True
    code_validate_retries: int = 1
    code_validate_merged: bool = False
    optimize_iterations: int = 1
    context_scale_steps: Tuple[float, ...] = (1.0, 0.6, 0.3)


@dataclass
class Config:
    llm: LLMConfig
    roles: Dict[str, RoleConfig]
    flow: FlowConfig
    sanitize_token_limit: Dict[str, int]
    dry_run_output_ratio: Dict[str, float]
    max_cost: Optional[float] = None
    keep_runs: int = 0


DEFAULT_SYSTEMS = {
    "architect": ("你是一名资深软件架构师。\n职责：把需求拆解成技术方案。\n"
                  "输出：## 需求理解 ## 技术选型 ## 模块划分 ## 数据流 "
                  "## 风险与取舍 ## 验收标准。\n约束：只做设计，不写完整代码。"),
    "developer": ("你是一名资深开发工程师。\n职责：严格按架构设计实现代码。\n"
                  "输出：## 实现说明 ## 代码 ## 运行方式 ## 已知局限 ## 澄清请求。\n"
                  "约束：Python 代码必须语法正确。"),
    "auditor": ("你是一名应用安全审计专家。\n输出：## 严重问题 ## 一般问题 "
                "## 缺失的输入校验 ## 敏感信息处理 ## 总体结论。"),
    "optimizer": ("你是一名性能与工程质量优化专家。\n输出：## 采纳的审计意见 "
                  "## 性能瓶颈 ## 改进后的关键代码 ## 后续待办 "
                  "## 迭代决策（需要二次实现：是/否）## 二次实现要点 ## 最终评估。\n"
                  "约束：只给增量改动。"),
}

DEFAULT_TEMPS = {"architect": 0.7, "developer": 0.5,
                 "auditor": 0.3, "optimizer": 0.5}

ORDER = ["architect", "developer", "auditor", "optimizer"]
ROLE_TITLES = {"architect": "架构师", "developer": "开发者",
               "auditor": "安全审计员", "optimizer": "优化师"}
DEPS = {"architect": [], "developer": ["architect"],
        "auditor": ["developer"],
        "optimizer": ["architect", "developer", "auditor"]}


def default_config() -> Config:
    return Config(
        llm=LLMConfig(),
        roles={k: RoleConfig(k, ROLE_TITLES[k], DEFAULT_SYSTEMS[k], DEFAULT_TEMPS[k])
               for k in ORDER},
        flow=FlowConfig(),
        sanitize_token_limit={"architect": 4000, "developer": 8000, "auditor": 6000},
        dry_run_output_ratio={"architect": 0.4, "developer": 0.9,
                              "auditor": 0.5, "optimizer": 0.4},
    )
