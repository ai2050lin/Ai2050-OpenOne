import json, shutil, sys, hashlib
from pathlib import Path

LEDGER=Path('data/rules/ledger.json')
shutil.copyfile(LEDGER,str(LEDGER)+'.bak_wgt')
d=json.loads(LEDGER.read_text(encoding='utf-8'))
rs=d['rules']

def next_id(prefix):
    nums=[]
    for r in rs:
        rid=r.get('id','')
        if rid.startswith(prefix+'-'):
            nums.append(int(rid.split('-')[-1]))
    return f'{prefix}-{max(nums)+1 if nums else 1}'

for cand in ('R-MET-50','R-MTH-39'):
    assert not [r for r in rs if r.get('id')==cand],f'collision: {cand}'

NOW='2026-12-06T05:10:00Z'
r1=dict(id=next_id('R-MET'),domain='met',
 topic='行为判据实现与预注册文字对照 + 行为模板续写落点（W1 排练两连拦）',
 title='行为计分实现必须逐字对照预注册判据；行为材料的续写落点必须落在答案词上（排练期断言）',
 claim='①预注册写「取两词集内最大 logit 定预测」（强制二选一），脚本却实现成「全局 top token 是否在正确集」——模型爱先吐 hedging 词（generally/neither）时，可用行为被误判成 0.000/BASELINE-WEAK，判决树走错分支。②A: 直接收口的问答模板，模型续写冠词/起句（top token 分布 A/The/An）而非裸形容词——行为材料必须让续写落点在答案词上，且排练期用 top-token 分布断言检查。',
 status='confirmed',confidence='high',
 criterion='①analyse 行为计分代码与预注册判据逐条对照，对照记录写进 conclusion.rules_note；②rehearsal 打印行为档 top-token 分布并断言答案词类占比非零（续写落点在答案词上），否则判材料缺陷拦在 launch 前。',
 measure=dict(
  W1_排练一='模板 Q..\\nA: 收口 → top token 全为 A/The/An → top-token 口径 acc=0.000',
  W1_排练二='模板改 A: An ant is → top token heavy32/big21/light17/neither13；强制比对 acc size 0.912 / weight 0.838；top-token 口径仍只有 0.40/0.575',
  根因='计分实现与预注册文字不一致 + 模板续写落点错位，两层缺陷互相掩护'),
 evidence=[dict(phase='3781',script='tests/gpt5/unaided_wgt_axis_glm9_v1.py',
   data='tests/gpt5/result/unaided_wgt_axis_glm9_v1/conclusion.json',model='GLM4-9B',
   run='routine-run-zksk6hi1',note='两次排练拦截均在 launch 前，正式运行零浪费')],
 retest='无（方法规则）；后续行为档自检须含「预注册判据↔计分代码」逐条对照清单',
 why='行为门是判决树第一分叉；计分口径错位会把可用行为误判成 BASELINE-WEAK，把 AXIS-MONOTONE 降级成「线索」，结论词级别（D10）被无端压低。',
 tags=['behavior-scoring','prereg-alignment','template-continuation-point','rehearsal-assertion'],
 keywords=dict(memo_tag='MEMO Phase 3781 候选 R-MET-50',model='GLM4-9B',run='routine-run-zksk6hi1'),
 supersedes=None,created_at=NOW,updated_at=NOW)
rs.append(r1)

r2=dict(id=next_id('R-MTH'),domain='mth',
 topic='合成自检场景的样本量必须使全部预注册判决门可达（W1 selftest 假失败×2）',
 title='selftest 合成场景的 n 必须先验核对「每个判决门在合成 n 下的可达性」',
 claim='Spearman 置换门 p<0.05 在 held-out n=4 时不可达（n=4 的置换零分布必然含 |ρ|=1，p_min≈0.084）；合成场景 n=8 名词使 AXIS-MONOTONE 永远过不了强门，selftest 连续假失败两次。合成场景样本量必须先验计算「理论最小 p / 门可达」，n_ho<8 禁用于置换类强门。',
 status='confirmed',confidence='high',
 criterion='①selftest 前对每个预注册判决门计算合成 n 下的理论可达性（置换门：n_ho≥8；符号门：n·门值对应二项 p<α）；②合成数据生成须用居中振幅（rank−median），否则共同分量会把符号预测压到 0.5 造成假失败。',
 measure=dict(
  假失败一='nouns=8 → held-out n=4 → p_perm≥0.084 → axis 场景 NO-AXIS',
  假失败二='符号预测未扣共同分量（残差=正振幅×rank）→ proj 全正 → 低半区误判 → sign_acc=0.5',
  修复='nouns=16（held-out 8，p≈0.0005）+ 投影按 derivation 半均值居中（D15）→ 五场景全过'),
 evidence=[dict(phase='3781',script='tests/gpt5/unaided_wgt_axis_glm9_v1.py',
   data='tests/gpt5_temp/wgt_selftest_out.txt',model='synthetic',run='local-selftest',
   note='两次假失败均未消耗 GPU 正式预算（selftest 纯 CPU）')],
 retest='无（方法规则）；置换类判据的合成场景最小 n 由零分布解析式先验给出',
 why='selftest 假失败有两条坏路径：浪费 GPU 排练轮次，或诱导「放宽阈值让 selftest 过」的违规修法。可达性先验核对一条就堵死两条。',
 tags=['selftest-power','permutation-gate','synthetic-sample-size','centering'],
 keywords=dict(memo_tag='MEMO Phase 3781 候选 R-MTH-39',model='synthetic',run='local-selftest'),
 supersedes=None,created_at=NOW,updated_at=NOW)
rs.append(r2)

d['version']=int(d.get('version',0))+1
LEDGER.write_text(json.dumps(d,ensure_ascii=False,indent=1),encoding='utf-8',newline='\n')
back=json.loads(LEDGER.read_text(encoding='utf-8'))
assert len(back['rules'])==len(rs) and back['version']==d['version']
sha=hashlib.sha256(LEDGER.read_bytes()).hexdigest()[:8]
print(json.dumps(dict(rules=len(rs),version=d['version'],added=[r1['id'],r2['id']],sha=sha),ensure_ascii=False))
