"""R-MTH-40 ingest: GPU budget must be calibrated from rehearsal wall-time (R-MTH-32 discipline)."""
import hashlib
import json
import shutil
from pathlib import Path

LEDGER=Path('data/rules/ledger.json')
assert LEDGER.is_file()
bak=LEDGER.with_suffix('.json.bak-wgt-inject-3782')
shutil.copyfile(LEDGER,bak)
d=json.loads(bak.read_bytes())
rs=d['rules']
new_id='R-MTH-40'
assert not any(r.get('id')==new_id for r in rs),'id collision, abort (R-MTH-32)'
rule=dict(id=new_id,topic='工程纪律',status='confirmed',added='2026-12-06',source_phase='3782',
    rule='GPU 预算禁凭臂表臂数估算：必须以 rehearsal 实测秒数（含引擎加载+B 档）×1.5 定标后再冻结协议。'
         'v1 预算 1500 s 臂数估算严重低估（实测 24.6 s/臂 ×124 臂 ≈3300 s），正式跑会被 worker 墙上时限杀死；'
         '以排练定标后重冻结（旧冻结 .bak 留档）。同族：R-MET-48（合成自检维度须取真实引擎形状——本轮 rand 方向'
         '维度误取 shape[0]=层数而非 shape[-1]=隐藏维，合成 D=8 侥幸同形测不出，靠第二次排练拦截）。')
rs.append(rule)
d['version']=int(d.get('version',0))+1
LEDGER.write_bytes(json.dumps(d,ensure_ascii=False,indent=1).encode())
chk=json.loads(LEDGER.read_bytes())
assert any(r['id']==new_id for r in chk['rules']) and chk['version']==d['version']
print(json.dumps(dict(rules=len(chk['rules']),version=chk['version'],added=new_id,
    backup=bak.name,sha=hashlib.sha256(LEDGER.read_bytes()).hexdigest()[:8]),ensure_ascii=False))
