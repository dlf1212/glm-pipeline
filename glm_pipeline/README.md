# GLM 混合角色流水线 v8

架构师 → 开发者（含澄清+校验）→ 安全审计员 → 优化师（含迭代闭环）。
**当前默认全部走 `glm-4.7-flash`（免费）。**

## 快速开始

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
cp .env.example .env   # 填 ZHIPU_API_KEY

python cli.py --validate-only --force-zero-price
python cli.py --dry-run --force-zero-price
python cli.py --force-zero-price
python cli.py --resume runs/20261213_120000 --force-zero-price --export-csv#!/usr/bin/env bash
set -euo pipefail
mkdir -p glm_pipeline && cd glm_pipeline

cat > requirements.txt << '__GLM_EOF__'
openai>=1.40.0
python-dotenv>=1.0.0
pyyaml>=6.0
httpx>=0.27.0
tiktoken>=0.7.0
pyflakes>=3.2.0
