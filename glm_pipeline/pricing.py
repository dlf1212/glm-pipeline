"""
pricing.py —— 计费核心：分段单价、thinking token 计费、provider 价格表

为什么存在：
    把"token 用量"翻译成"人民币成本"。分档计费、推理 token 计价、不同
    provider 的价格差异集中于此。usage.py 只管计数，不碰钱。

改动会影响什么：
    - segment_price() 阈值 → 所有成本数字
    - PROVIDER_PRICES → 官方调价时必须同步
    - validate_price_config() → cli.py 的 --force-zero-price
    - 不依赖 config.py，可单独测试。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Tuple

log = logging.getLogger("pipeline.pricing")


@dataclass(frozen=True)
class ModelPrice:
    """
    每千 token 单价（元）。

    约定：本类是值对象，frozen 防止运行时被意外改写。需临时调价时用
    dataclasses.replace(old, output_per_k=...) 生成新实例，不要原地改。
    """
    input_per_k: float = 0.002
    output_per_k: float = 0.008
    thinking_per_k: float = 0.008


INPUT_SEGMENT_THRESHOLD_OFFICIAL = 32_000
OUTPUT_SEGMENT_THRESHOLD_OFFICIAL = 200
OUTPUT_SEGMENT_THRESHOLD_INFERRED = 2_000

TIERED_THRESHOLD_INFERRED = True

DEFAULT_INPUT_SEGMENT_THRESHOLD = INPUT_SEGMENT_THRESHOLD_OFFICIAL
DEFAULT_OUTPUT_SEGMENT_THRESHOLD = OUTPUT_SEGMENT_THRESHOLD_INFERRED


# 单位：元/千 token
PROVIDER_PRICES: Dict[str, Dict[str, ModelPrice]] = {
    # 智谱 bigmodel.cn（2026-12 官方开放平台）
    "zhipu": {
        # GLM-4.7 基础档：输入 2 元/M 输出 8 元/M
        "glm-4.7": ModelPrice(0.002, 0.008, 0.008),
        # GLM-4.7-Flash：官方公告 2026-01-20「免费调用」
        "glm-4.7-flash": ModelPrice(0.0, 0.0, 0.0),
    },
    # 火山方舟（2026-09 文档）
    "volcengine": {
        "glm-4.7": ModelPrice(0.002, 0.008, 0.008),
        "glm-4.7-flash": ModelPrice(0.0, 0.0, 0.0),
    },
    # AWS Bedrock（2026-11 目录，按 7.2 汇率粗算）
    "bedrock": {
        "glm-4.7": ModelPrice(0.00432, 0.01584, 0.01584),
        "glm-4.7-flash": ModelPrice(0.000504, 0.00288, 0.00288),
    },
}


def get_provider_prices(provider: str) -> Dict[str, ModelPrice]:
    prices = PROVIDER_PRICES.get(provider.lower())
    if prices is None:
        log.warning("未知 provider=%s，价格表为空，成本将记为 0", provider)
        return {}
    return prices


def segment_price(
    model: str, input_tokens: int, output_tokens: int,
    base_price: ModelPrice, *,
    input_threshold_tokens: int = DEFAULT_INPUT_SEGMENT_THRESHOLD,
    output_threshold_tokens: int = DEFAULT_OUTPUT_SEGMENT_THRESHOLD,
) -> Tuple[ModelPrice, str]:
    """
    返回 (有效单价, 计价类型)。计价类型 "基础" 或 "分段"。

    分档（二维：输入与输出共同决定）：
        输入 <32K 且输出 <200t  → 2/8 元/M
        输入 <32K 且输出 ≥200t  → 3/14 元/M
        输入 ≥32K                → 4/16 元/M
        Flash 不分档，直接 base_price
    """
    if "flash" in model.lower():
        return base_price, "基础"

    eff_in = base_price.input_per_k
    eff_out = base_price.output_per_k
    eff_th = base_price.thinking_per_k
    kind = "基础"

    if input_tokens >= input_threshold_tokens:
        eff_in = max(eff_in, 0.004)
        eff_out = max(eff_out, 0.016)
        eff_th = max(eff_th, 0.016)
        kind = "分段"

    if output_tokens >= output_threshold_tokens:
        eff_in = max(eff_in, 0.003)
        eff_out = max(eff_out, 0.014)
        eff_th = max(eff_th, 0.014)
        kind = "分段"

    return ModelPrice(eff_in, eff_out, eff_th), kind


def estimate_cost(price: ModelPrice, prompt: int, completion: int,
                  thinking: int) -> float:
    return (prompt / 1000 * price.input_per_k
            + completion / 1000 * price.output_per_k
            + thinking / 1000 * price.thinking_per_k)


PROVIDER_BASE_URL_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "zhipu": ("bigmodel.cn", "open.bigmodel.cn"),
    "volcengine": ("volces.com", "ark.cn-beijing.volces.com"),
    "bedrock": ("amazonaws.com", "bedrock-runtime"),
}


def detect_provider_mismatch(provider: str, base_url: str) -> bool:
    patterns = PROVIDER_BASE_URL_PATTERNS.get(provider.lower())
    if not patterns:
        return False
    return not any(p in base_url for p in patterns)


def validate_price_config(premium_price: ModelPrice,
                          fallback_price: ModelPrice,
                          *, force_zero_price: bool = False
                          ) -> Tuple[bool, str | None]:
    problems = []
    for name, pr in (("premium_price", premium_price),
                     ("fallback_price", fallback_price)):
        for f in ("input_per_k", "output_per_k", "thinking_per_k"):
            if getattr(pr, f) < 0:
                problems.append(f"{name}.{f} 为负")

    if (fallback_price.input_per_k == 0
            and fallback_price.output_per_k == 0
            and fallback_price.thinking_per_k == 0):
        msg = ("fallback_price 三项全为 0：当前配置为免费调用，"
               "如实际走付费 provider 会导致成本统计为 0。"
               "若确认免费请加 --force-zero-price；否则请填真实单价。")
        if force_zero_price:
            log.warning("%s（已 --force-zero-price 放行）", msg)
        else:
            problems.append(msg)

    if fallback_price.output_per_k < fallback_price.input_per_k:
        log.warning("fallback_price 输出价低于输入价，请确认")

    return (False, "；".join(problems)) if problems else (True, None)


def warn_if_inferred_threshold(output_threshold: int) -> None:
    if TIERED_THRESHOLD_INFERRED and output_threshold != OUTPUT_SEGMENT_THRESHOLD_OFFICIAL:
        log.warning(
            "输出分段阈值当前 %d token（推断值，TIERED_THRESHOLD_INFERRED=True），"
            "官方 %d token（0.2K）。严格对齐官方请设 %d。",
            output_threshold, OUTPUT_SEGMENT_THRESHOLD_OFFICIAL,
            OUTPUT_SEGMENT_THRESHOLD_OFFICIAL)
