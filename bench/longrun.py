import json, time, random, signal, argparse, traceback
from datetime import datetime, timedelta
from pathlib import Path

STATE = "bench/state.json"
RESULT = "bench/results.jsonl"
BUDGET = "bench/budget.json"
STOP = False

def on_sig(s, f):
    global STOP
    STOP = True
    print(f"\n[信号{s}] 正在保存进度...", flush=True)
signal.signal(signal.SIGINT, on_sig)
signal.signal(signal.SIGTERM, on_sig)

def load(p, d):
    return json.loads(Path(p).read_text()) if Path(p).exists() else d

def save(p, d):
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2))

def run_one(task, verbose=False):
    try:
        from pipeline import run_pipeline
        t0 = time.time()
        out = run_pipeline(task)
        u = out.get("usage", {}) if isinstance(out, dict) else {}
        return True, time.time()-t0, u.get("total_tokens", 0), None
    except Exception as e:
        if verbose: traceback.print_exc()
        return False, 0.0, 0, f"{type(e).__name__}: {e}"

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=20)
ap.add_argument("--tasks", default="bench/tasks.jsonl")
ap.add_argument("--mock", action="store_true")
ap.add_argument("--loop", action="store_true")
ap.add_argument("--verbose", action="store_true")
a = ap.parse_args()

tasks = [json.loads(l) for l in open(a.tasks, encoding="utf-8") if l.strip()]
st = load(STATE, {"done":0,"idx":0,"started_at":None,"errors":0,"retries":0})
bd = load(BUDGET, {"max_tokens":20000000,"max_cost":200.0,"spent_tokens":0,"spent_cost":0.0})
if not st["started_at"]: st["started_at"] = datetime.now().isoformat()

deadline = datetime.now() + timedelta(hours=a.hours)
print(f"[启动] 任务数={len(tasks)} 续跑位置={st['idx']} 截止={deadline.isoformat()}", flush=True)

while datetime.now() < deadline and not STOP:
    if st["idx"] >= len(tasks):
        if a.loop: st["idx"] = 0
        else: print("[完成] 全部任务跑完", flush=True); break
    if bd["spent_tokens"] >= bd["max_tokens"] or bd["spent_cost"] >= bd["max_cost"]:
        print("[熔断] 超出预算，停止", flush=True); break

    task = tasks[st["idx"]]
    if a.mock:
        latency = random.uniform(0.8, 6.0); tokens = random.randint(500, 8000)
        ok = random.random() > 0.03
        err = None if ok else "MockError: 模拟429限流"
        time.sleep(min(latency, 2.0))
    else:
        ok, latency, tokens, err = run_one(task, a.verbose)

    if not ok:
        st["errors"] += 1
        for att in range(3):
            time.sleep(2 ** att); st["retries"] += 1
            if a.mock:
                if random.random() > 0.3: ok = True; break
            else:
                ok, latency, tokens, err = run_one(task, a.verbose)
                if ok: break

    with open(RESULT, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.now().isoformat(), "task_id": task["task_id"],
                            "mode": task["mode"], "ok": ok, "latency": round(latency,3),
                            "tokens": tokens, "err": err}, ensure_ascii=False) + "\n")

    bd["spent_tokens"] += tokens; st["done"] += 1; st["idx"] += 1
    save(STATE, st); save(BUDGET, bd)

    if st["done"] % 20 == 0:
        left = (deadline - datetime.now()).total_seconds()/3600
        print(f"[{st['done']}] idx={st['idx']} 错误={st['errors']} token={bd['spent_tokens']} 剩余={left:.2f}h", flush=True)

st["finished_at"] = datetime.now().isoformat(); save(STATE, st)
print(f"[停止] 完成={st['done']} 错误={st['errors']} 重试={st['retries']}", flush=True)
