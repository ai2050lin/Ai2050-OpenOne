# -*- coding: utf-8 -*-
"""Ingest R-MET-52 (new-model engine official-reference sanity gate) - R-MTH-32 discipline."""
import hashlib
import json
import shutil
from pathlib import Path

LEDGER=Path('data/rules/ledger.json')
bak=LEDGER.with_suffix('.json.bak')
shutil.copyfile(LEDGER,bak)
before=hashlib.sha256(LEDGER.read_bytes()).hexdigest()[:8]
d=json.loads(LEDGER.read_text(encoding='utf-8'))
rs=d['rules']
ids={r.get('rule_id') or r.get('id') for r in rs}
assert 'R-MET-52' not in ids,'rule id collision (R-MTH-32)'

r1=dict(id='R-MET-52',topic='工程纪律',status='confirmed',added='2026-12-06',source_phase='3784',
 rule='新增模型引擎上线门：任何首次使用的模型引擎必须先通过「官方完整加载对照」——(a) 单 prompt top-token 对照（引擎 vs AutoModelForCausalLM 完整加载，top1 一致且 logit diff 在 bf16 kernel 噪声量级）；(b) 同输入逐层等价断言（引擎层 vs 官方层输出 diff=0，至少抽首/中/尾 3 层）；(c) 带 left-pad 与不带 pad 两种前向都过对照。本条源于 W3（Phase 3784）：Qwen3-4B 引擎漏 QK-Norm（q_norm/k_norm 是 Qwen3 特有架构）导致排练4 产出垃圾数据（base acc 0.52 随机、top token 为 \\n/aaaaaaaa），险被当作「行为地板」接受；排练数字可疑（top token 非正常续写、acc≈随机、E1 峰落在 L0 嵌入层）时应触发引擎诊断而非直接接受判决。相关：R-MET-50（计分层 top-token 断言）、R-MET-48（合成维度真实形状）、R-MTH-40（预算实测定标）。')
rs.append(r1)
d['version']=int(d.get('version',0))+1
tmp=LEDGER.with_suffix('.json.tmp')
tmp.write_text(json.dumps(d,ensure_ascii=False,indent=1),encoding='utf-8')
tmp.replace(LEDGER)
d2=json.loads(LEDGER.read_text(encoding='utf-8'))
assert any((x.get('rule_id') or x.get('id'))=='R-MET-52' for x in d2['rules'])
after=hashlib.sha256(LEDGER.read_bytes()).hexdigest()[:8]
print(json.dumps(dict(rules=len(d2['rules']),version=d2['version'],added='R-MET-52',bak_sha=before,sha=after),ensure_ascii=False))
