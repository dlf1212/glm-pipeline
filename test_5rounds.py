import sys, os, time
sys.path.insert(0, os.getcwd())
from pipeline import run_pipeline

ok = fail = empty = 0
for i in range(5):
    t = time.time()
    try:
        r = run_pipeline('写一个 C++ 的 splay 树头文件, 只要代码', max_tokens=16384)
        elapsed = time.time() - t
        
        # 检查是否真的成功
        usage = r.get('usage') or {}
        tokens = usage.get('total_tokens') or 0
        
        if tokens == 0:
            print(f'[{i}] EMPTY {elapsed:.1f}s tokens=0 (疑似空响应)', flush=True)
            empty += 1
        else:
            print(f'[{i}] ok {elapsed:.1f}s tokens={tokens}', flush=True)
            ok += 1
    except Exception as e:
        elapsed = time.time() - t
        print(f'[{i}] FAIL {elapsed:.1f}s {str(e)[:80]}', flush=True)
        fail += 1
    
    time.sleep(5)

print(f'\n=== 结果 ===')
print(f'成功: {ok}/5')
print(f'空响应: {empty}/5')
print(f'失败: {fail}/5')
