import os, re, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
os.environ["PYTHONIOENCODING"]="utf-8"
title="NIH Object Colors 数据结构与许可适用性审计"
py=sys.executable
res=subprocess.run([py,str(root/"tools/memo_phase.py"),"next","--title",title,"--target","gpt5"],cwd=root,capture_output=True,text=True,encoding="utf-8",check=True)
print(res.stdout.strip())
m=re.search(r'"phase"\s*:\s*(\d+)',res.stdout)
if not m: raise SystemExit("could not parse phase number")
phase=m.group(1)
subprocess.run([py,str(root/"tools/memo_phase.py"),"append","--phase",phase,"--body",str(root/"tests/gpt5_temp/nei_object_color_phase_body.md"),"--target","gpt5","--title",title,"--no-stub"],cwd=root,check=True)
print(f"APPENDED_PHASE={phase}")
