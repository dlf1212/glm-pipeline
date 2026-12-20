import json, random, hashlib, argparse

random.seed(20261217)

MODES = ["summarize","translate","classify","extract","rewrite","qa",
         "code_review","sql_gen","rag_search","tool_call","multi_hop",
         "debate","plan","critique","format_convert"]
DOMAINS = ["金融研报","医疗问诊","法律合同","电商客服","教育题库",
           "运维日志","科研论文","游戏文案","政务公文","供应链"]

def rand_text(n):
    pool = "数据分析模型推理优化调度并发容错限流重试幂等缓存降级熔断可观测性"
    return "".join(random.choice(pool) for _ in range(n))

def build(i, mode):
    d = random.choice(DOMAINS)
    t = {"task_id": f"T{i:05d}", "mode": mode, "domain": d,
         "priority": random.choice(["P0","P1","P2","P3"]),
         "context_chars": random.choice([200,800,2000,5000,12000]),
         "max_hops": random.randint(1,6),
         "need_tools": random.random() < 0.4,
         "expect_json": random.random() < 0.5,
         "tags": random.sample(["长文本","多轮","敏感词","空输入","重复","乱码"], k=random.randint(0,3)),
         "payload": f"[{d}] 执行 {mode}，输入: {rand_text(150)}"}
    t["sig"] = hashlib.md5(json.dumps(t, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
    return t

ap = argparse.ArgumentParser()
ap.add_argument("--count", type=int, default=2000)
ap.add_argument("--out", default="bench/tasks.jsonl")
a = ap.parse_args()
with open(a.out, "w", encoding="utf-8") as f:
    for i in range(a.count):
        f.write(json.dumps(build(i, random.choice(MODES)), ensure_ascii=False) + "\n")
print(f"生成 {a.count} 个任务 -> {a.out}")
