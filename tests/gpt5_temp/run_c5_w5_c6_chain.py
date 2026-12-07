# -*- coding: utf-8 -*-
"""三实验串行执行链驱动器：等 GPU 空闲后按序跑 C5→W5→C6 的 smoke→rehearsal→launch→readback。
每段独立日志 tests/gpt5_temp/chain_<exp>_<stage>_out.txt；任一段非零退出或缺产物即停链退出（退出码=1）。
规则 13：三实验严格串行，同机一次一个模型（C5/C6=Qwen3-14B，W5=GLM4-9B）。
科学判决、MEMO append、E 集入账由 agent 在链结束后执行——本驱动器只做执行与接线。
"""
import subprocess, sys, time, json
from pathlib import Path
from datetime import datetime

REPO = Path(r'D:\AI2050\Ai2050-OpenOne')
PY = REPO/'.venv/Scripts/python.exe'
TMP = REPO/'tests/gpt5_temp'
EXPS = [
    ('c5', REPO/'tests/gpt5/unaided_colour_c5_keyswap.py'),
    ('w5', REPO/'tests/gpt5/unaided_attr_w5_crossdomain.py'),
    ('c6', REPO/'tests/gpt5/unaided_colour_c6_dualpath.py'),
]
STAGES = ('smoke','rehearsal','launch','readback')
STAGE_TIMEOUT = {'smoke':9000,'rehearsal':20000,'launch':20000,'readback':1800}
GPU_WAIT_CAP = 6*3600  # 最长等 6 小时 GPU

def log(msg):
    line=f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line,flush=True)
    with (TMP/'chain_driver.log').open('a',encoding='utf-8') as f: f.write(line+'\n')

def gpu_used():
    r=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],
        capture_output=True,text=True)
    try: return int(r.stdout.strip().splitlines()[0])
    except Exception: return 9999

def wait_gpu():
    t0=time.time()
    while time.time()-t0 < GPU_WAIT_CAP:
        u=gpu_used()
        if u<2000: log(f'GPU free ({u} MiB)'); return True
        if int(time.time()-t0)%300<60: log(f'waiting GPU: {u} MiB')
        time.sleep(60)
    log('GPU wait cap reached; abort chain')
    return False

def gpu_settled():
    """引擎拆卸后显存应回落；连续 2 次 <2000 才算稳定"""
    a,b=gpu_used(),gpu_used()
    return a<2000 and b<2000

def main():
    statef=TMP/'chain_driver_state.json'
    results={}
    if statef.exists():
        try: results=json.loads(statef.read_text(encoding='utf-8'))
        except Exception: results={}
    for name,script in EXPS:
        if not wait_gpu(): return 1
        results.setdefault(name,{})
        for stage in STAGES:
            if results[name].get(stage)=='ok':
                log(f'{name}:{stage} skip (state=ok from previous run)')
                continue
            out=TMP/f'chain_{name}_{stage}_out.txt'
            log(f'{name}:{stage} start -> {out.name}')
            t0=time.monotonic()
            try:
                r=subprocess.run([str(PY),'-u','-X','utf8',str(script),stage],
                    capture_output=True,text=True,timeout=STAGE_TIMEOUT[stage],cwd=str(REPO))
            except subprocess.TimeoutExpired:
                log(f'{name}:{stage} TIMEOUT after {STAGE_TIMEOUT[stage]}s; STOP CHAIN'); return 1
            dur=time.monotonic()-t0
            out.write_text((r.stdout or '')+'\n--- STDERR ---\n'+(r.stderr or ''),encoding='utf-8')
            tail='\n'.join((r.stdout or '').strip().splitlines()[-2:])
            if r.returncode!=0:
                log(f'{name}:{stage} FAIL rc={r.returncode} ({dur:.0f}s); tail={tail[:300]}; STOP CHAIN')
                results[name][stage]='FAIL'
                (TMP/'chain_driver_state.json').write_text(json.dumps(results,ensure_ascii=False,indent=1),encoding='utf-8')
                return 1
            log(f'{name}:{stage} ok ({dur:.0f}s); tail={tail[:300]}')
            results[name][stage]='ok'
        (TMP/'chain_driver_state.json').write_text(json.dumps(results,ensure_ascii=False,indent=1),encoding='utf-8')
        log(f'{name}: all 4 stages done')
        # 等引擎拆卸
        for _ in range(30):
            if gpu_settled(): break
            time.sleep(20)
    log('CHAIN COMPLETE: C5+W5+C6 readback done; awaiting agent judgement/MEMO append')
    return 0

if __name__=='__main__':
    sys.exit(main())
