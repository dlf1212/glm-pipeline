#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单任务长时迭代：死磕一个 C++ 洛谷算法库，无行数/格式限制"""
import os, sys, json, time, argparse, subprocess, glob, random, traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import run_pipeline

REPO = "repo_luogu_cpp"
STATE = "bench/single_state.json"

# ---------- 任务定义 ----------
MODULES = [
    ("splay",        "Splay 树：区间翻转、第k大、前驱后继、LCT 前置操作"),
    ("treap",        "Treap：按值/按位置分裂合并、隐式 Treap 序列操作"),
    ("scapegoat",    "替罪羊树：重构式平衡、静态化、暴力重建"),
    ("redblack",     "红黑树：完整插入删除、颜色调整、迭代器"),
    ("leftist",      "左偏树 + 斜堆 + 配对堆：可并堆全家桶"),
    ("persistent_st","可持久化线段树/主席树：区间第k大、树上差分"),
    ("tree_in_tree", "树套树：树状数组套动态开点线段树，动态二维数点"),
    ("kdtree",       "KD 树：k维最近邻、矩形查询、平衡重构"),
    ("seg_merge",    "线段树合并 + 分块 + 莫队（含修改莫队）"),
    ("dinic",        "Dinic 最大流：当前弧优化、多路增广、GAP 优化"),
    ("isap_hlpp",    "ISAP + HLPP 最高标号预流推进"),
    ("mcmf",         "费用流：SPFA 版 + Dijkstra 势函数版 + 多路增广"),
    ("bounded_flow", "上下界网络流：有源汇/无源汇可行流、最大流"),
    ("mst_graph",    "最小树形图：朱刘算法 O(VE) 与 O(E log V)"),
    ("sam",          "后缀自动机 SAM：parent树、endpos、不同子串计数"),
    ("sa_is",        "后缀数组 SA-IS 线性构建 + LCP (Kasai) + 稀疏表"),
    ("ac_auto",      "AC 自动机：多模式串匹配、fail树、字典树优化"),
    ("pam",          "回文自动机 PAM：最长回文子串、回文序列计数"),
    ("ext_kmp",      "扩展 KMP / Z 函数 / KMP / Boyer-Moore"),
    ("str_hash",     "双模数字符串哈希 + 后缀树 Ukkonen 构建"),
    ("geom",         "计算几何：凸包 Andrew、旋转卡壳、半平面交、闵可夫斯基和"),
    ("math_adv",     "数论：Miller-Rabin、Pollard-rho、原根、BSGS、杜教筛"),
    ("matrix",       "矩阵快速幂 + 线性递推 Kitamasa + BM 求递推式"),
    ("bit_opt",      "位运算技巧：高维前缀和、SOS DP、快速 Walsh-Hadamard"),
    ("final",        "整合：统一测试主函数、洛谷原题样例验证、性能基准"),
]

BASE_PROMPT = """你现在是一位 IOI/NOI 金牌选手，正在为洛谷 OJ 编写一个 C++17 高级算法库。

【硬性要求】
1. 语言：C++17，洛谷 OI 风格——紧凑、高效、少注释废话、变量名简短
2. 命名空间：luogu::ds（数据结构）/ luogu::graph（图论）/ luogu::string（字符串）/ luogu::math（数学）/ luogu::geom（几何）
3. 每个模块一个头文件，#pragma once，不依赖外部库
4. 复杂度必须达到理论最优（平衡树 O(log n)、SAM O(n) 等）
5. 代码行数不限，追求完整与正确，宁可长也不要省略
6. 格式不限，可以是纯代码，不需要 markdown 包裹
7. 必须能直接 g++ -std=c++17 -O2 编译通过

【本轮任务】
模块：{mod_name}
内容：{mod_desc}

【已有代码库结构】
{existing}

请输出该模块的完整 C++ 头文件代码，文件名 {mod_name}.h，包含完整实现和至少 3 个洛谷原题样例的验证 main 函数（用 #ifdef LOCAL_TEST 包裹）。
直接输出代码，不要解释。
"""

IMPROVE_PROMPT = """继续完善洛谷 C++ 算法库。当前代码库已有：
{existing}

【本轮改进目标】{mod_name}
{mod_desc}

要求：
1. 检查已有实现的正确性，修复边界 bug（空输入、单元素、重复元素、极值）
2. 补充缺失功能
3. 增加洛谷原题测试用例
4. 优化常数（减少虚函数、用数组代替 vector、手写内存池）
5. 行数不限，越完整越好
直接输出改进后的完整代码，不要解释。
"""


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE, encoding="utf-8"))
    return {"round": 0, "done": [], "start": time.time(), "tokens": 0}


def write_status(st, extra=None):
    """实时状态快照，供外部监控"""
    files = glob.glob(f"{REPO}/*.h") + glob.glob(f"{REPO}/*.cpp")
    total_lines = 0
    for f in files:
        try: total_lines += sum(1 for _ in open(f, encoding="utf-8", errors="ignore"))
        except Exception: pass
    snap = {
        "round": st.get("round", 0),
        "done_modules": st.get("done", []),
        "tokens": st.get("tokens", 0),
        "elapsed_h": round((time.time() - st.get("start", time.time())) / 3600, 2),
        "files": len(files),
        "total_lines": total_lines,
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra: snap.update(extra)
    json.dump(snap, open("bench/STATUS.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return snap


def save_state(s):
    os.makedirs("bench", exist_ok=True)
    json.dump(s, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def repo_snapshot(limit=4000):
    os.makedirs(REPO, exist_ok=True)
    files = sorted(glob.glob(f"{REPO}/*.h")) + sorted(glob.glob(f"{REPO}/*.cpp"))
    if not files:
        return "（空，尚未开始）"
    lines = []
    for f in files:
        sz = os.path.getsize(f)
        nl = sum(1 for _ in open(f, encoding="utf-8", errors="ignore"))
        lines.append(f"{os.path.basename(f)}  ({nl} 行, {sz} B)")
    head = "\n".join(lines)
    total = sum(sum(1 for _ in open(f, encoding="utf-8", errors="ignore")) for f in files)
    return f"共 {len(files)} 个文件，{total} 行\n{head}"[:limit]


def harvest(out_dir, mod):
    """把本轮产出落盘到 repo"""
    if not out_dir or not os.path.isdir(out_dir):
        return 0
    os.makedirs(REPO, exist_ok=True)
    n = 0
    for f in glob.glob(f"{out_dir}/**/*.h", recursive=True) + \
             glob.glob(f"{out_dir}/**/*.cpp", recursive=True) + \
             glob.glob(f"{out_dir}/**/*.cc", recursive=True):
        try:
            txt = open(f, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        if len(txt) < 50:
            continue
        base = os.path.basename(f)
        dst = os.path.join(REPO, base)
        old = open(dst, encoding="utf-8", errors="ignore").read() if os.path.exists(dst) else ""
        if len(txt) > len(old):
            open(dst, "w", encoding="utf-8").write(txt)
            n += 1
    return n


def try_compile():
    files = glob.glob(f"{REPO}/*.cpp")
    if not files:
        return None
    src = files[0]
    r = subprocess.run(["g++", "-std=c++17", "-O2", "-fsyntax-only", src],
                       capture_output=True, text=True, timeout=120)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=20)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--cool", type=int, default=5, help="轮间隔秒")
    args = ap.parse_args()

    os.makedirs("bench", exist_ok=True)
    os.makedirs(REPO, exist_ok=True)
    st = load_state()
    print("[DBG] state:", st, flush=True)
    deadline = st["start"] + args.hours * 3600
    # 续跑时重置起始时间基准
    if st["round"] == 0:
        st["start"] = time.time()
        deadline = st["start"] + args.hours * 3600

    print(f"[START] 预算 {args.hours}h  已完成轮次 {st['round']}", flush=True)

    while time.time() < deadline:
        rnd = st["round"]
        # 轮次 -> 模块（25 个模块循环，第二轮起进入改进模式）
        idx = rnd % len(MODULES)
        mod, desc = MODULES[idx]
        phase = "new" if rnd < len(MODULES) else "improve"
        snap = repo_snapshot()

        if phase == "new":
            prompt = BASE_PROMPT.format(mod_name=mod, mod_desc=desc, existing=snap)
        else:
            prompt = IMPROVE_PROMPT.format(mod_name=mod, mod_desc=desc, existing=snap)

        left = (deadline - time.time()) / 3600
        print(f"\n[R{rnd:03d}] {phase:7s} {mod:15s} 剩余 {left:.2f}h", flush=True)

        t0 = time.time()
        try:
            res = run_pipeline(prompt, max_tokens=args.max_tokens)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"  !! {e}", flush=True)
            traceback.print_exc()
            st["round"] += 1
            save_state(st)
            time.sleep(args.cool)
            continue

        dt = time.time() - t0
        out_dir = res.get("out_dir") if isinstance(res, dict) else None
        tok = res.get("usage", {}).get("total_tokens", 0) if isinstance(res, dict) else 0
        st["tokens"] += tok or 0
        saved = harvest(out_dir, mod)
        ok = try_compile()

        print(f"  status={res.get('status') if isinstance(res,dict) else '?'} "
              f"{dt:.1f}s tokens={tok} files+={saved} compile={ok}", flush=True)

        # 每轮存档
        os.makedirs(f"{REPO}/_snapshots", exist_ok=True)
        subprocess.run(f"tar czf {REPO}/_snapshots/r{rnd:03d}.tgz -C {REPO} "
                       f"--exclude=_snapshots . 2>/dev/null", shell=True)

        st["round"] += 1
        if phase == "new" and mod not in st["done"]:
            st["done"].append(mod)
        save_state(st)
        snap = write_status(st, {"last_module": mod, "last_phase": phase,
                                 "last_status": res.get("status") if isinstance(res, dict) else "?",
                                 "last_tokens": tok, "last_compile": ok})
        print(f"  [STATUS] 轮{snap['round']} 文件{snap['files']} "
              f"总行数{snap['total_lines']} tokens{snap['tokens']}", flush=True)
        time.sleep(args.cool)

    print(f"\n[DONE] 共 {st['round']} 轮，{st['tokens']} tokens", flush=True)
    subprocess.run(f"ls -la {REPO}/ && wc -l {REPO}/*.h {REPO}/*.cpp 2>/dev/null | tail -5",
                   shell=True)


if __name__ == "__main__":
    main()
