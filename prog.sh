#!/bin/bash
cd ~/glm_pipeline || exit
while true; do
  clear
  echo "===== $(date '+%m-%d %H:%M:%S')  (Ctrl+C 退出) ====="
  P=$(pgrep -f single_task_20h.py | head -1)
  if [ -n "$P" ]; then
    echo "进程: 运行中 PID=$P 已运行 $(ps -o etime= -p $P | tr -d ' ')"
  else
    echo "进程: 已停止 !!"
  fi
  if [ -f bench/STATUS.json ]; then
    python3 - << 'PY'
import json
s = json.load(open('bench/STATUS.json'))
print("轮次 %s  模块 %s [%s]" % (s['round'], s.get('last_module','?'), s.get('last_phase','?')))
print("耗时 %sh  累计token %s" % (s['elapsed_h'], s['tokens']))
print("文件 %s个  总行数 %s" % (s['files'], s['total_lines']))
print("上轮 status=%s tokens=%s compile=%s" % (s.get('last_status'), s.get('last_tokens'), s.get('last_compile')))
PY
  else
    echo "状态: 第一轮未完成 (STATUS.json 未生成)"
  fi
  echo "空转 $(grep -c '思考耗尽配额' run_20h.log 2>/dev/null)次 | 429 $(grep -c '429' run_20h.log 2>/dev/null)次 | 已完成轮数 $(grep -c '^\[R' run_20h.log 2>/dev/null)"
  echo "代码量: $(wc -l repo_luogu_cpp/*.h repo_luogu_cpp/*.cpp 2>/dev/null | tail -1)"
  echo "--- 最近日志 ---"
  tail -10 run_20h.log 2>/dev/null
  sleep 60
done
