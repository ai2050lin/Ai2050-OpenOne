# -*- coding: utf-8 -*-
"""C17c 单实验执行链：search→freeze→smoke→rehearsal→launch→readback。
每段独立日志 tests/gpt5_temp/chain_c17c_<stage>_out.txt；任一段非零退出或缺产物即停链退出（退出码=1）。
判决、MEMO append、E 集入账由 agent 在链结束后执行。
"""
import subprocess, sys, time, json
from pathlib import Path
from datetime import datetime

REPO = Path(r'D:\AI2050\Ai2050-OpenOne')
PY = REPO/'.venv/Scripts/python.exe'
TMP = REPO/'tests/gpt5_temp'
EXPS = [('c17c', REPO/'tests/gpt5/unaided_colour_c17c_q14_agrcalib.py')]
STAGES = ('search','freeze','smoke','rehearsal','launch','readback')
STAGE_TIMEOUT = {'search':900,'freeze':900,'smoke':7200,'rehearsal':9000,'launch':9000,'readback':1800}
GPU_WAIT_CAP = 2*3600

def log(msg):
    line=f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line,flush=True)
    with (TMP/'chain_c17c_driver.log').open('a',encoding='utf-8') as f: f.write(line+'\n')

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

def main():
    statef=TMP/'chain_c17c_state.json'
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
                (out).write_text((r.stdout or '')+'\n[STDERR]\n'+(r.stderr or ''),encoding='utf-8')
                dt=round(time.monotonic()-t0,1)
                if r.returncode!=0:
                    log(f'{name}:{stage} FAIL rc={r.returncode} ({dt}s); tail: {(r.stderr or r.stdout or "")[-400:]}')
                    results[name][stage]='fail';statef.write_text(json.dumps(results),encoding='utf-8')
                    return 1
                results[name][stage]='ok';statef.write_text(json.dumps(results),encoding='utf-8')
                log(f'{name}:{stage} ok ({dt}s)')
            except subprocess.TimeoutExpired:
                log(f'{name}:{stage} TIMEOUT after {STAGE_TIMEOUT[stage]}s')
                results[name][stage]='timeout';statef.write_text(json.dumps(results),encoding='utf-8')
                return 1
    log('CHAIN COMPLETE')
    return 0

if __name__=='__main__':
    sys.exit(main())
