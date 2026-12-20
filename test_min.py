import os
from dotenv import load_dotenv
load_dotenv()

key = os.getenv("GLM_API_KEY")
base = os.getenv("GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
model = os.getenv("GLM_MODEL", "glm-4-flash")

print("API Key:", "已加载" if key else "未找到!")
print("Base URL:", base)
print("Model:", model)

if not key:
    raise SystemExit("请先在 .env 里配置 GLM_API_KEY")

import requests
r = requests.post(
    f"{base}/chat/completions",
    headers={"Authorization": f"Bearer {key}"},
    json={"model": model, "messages": [{"role": "user", "content": "说一句话测试"}], "max_tokens": 20},
    timeout=30
)
print("HTTP状态:", r.status_code)
print("返回:", r.text[:500])
