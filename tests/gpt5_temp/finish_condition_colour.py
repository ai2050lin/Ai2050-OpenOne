from research_memo import append_note
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/gpt5'))
from vaw_state_colour import OUT,read,save,file_sha

state=ROOT/read(OUT/'closeout.json')['work']
sources=read(state/'source.json')
evidence=read(OUT/'readback.json')
for n in ('source.json','case_results.jsonl','cells.jsonl','frequencies.json','物品原值-3D.html'):
    assert evidence[n]==file_sha(state/n)
manifest=OUT/'train-cleanup.json'
if not manifest.exists():
    selected=[]
    for key in ('train_part1','train_part2'):
        obj=sources[key];name=key+'.json';f=OUT/name
        assert obj['file']==name and f.resolve()==OUT.resolve()/name and f.stat().st_size>0 and file_sha(f)==obj['sha256']
        selected.append(dict(name=name,bytes=f.stat().st_size,sha256=obj['sha256'],rebuild=obj['url']))
    save(manifest,dict(entries=selected,reason='完整训练下载仅用于本次预注册普查；色标、分组、反例和文件来源已中心逐件读回。验证及测试集仍属父运行。'))
data=read(manifest)
for s in data['entries']:
    f=OUT/s['name']
    assert s['name'] in ('train_part1.json','train_part2.json') and f.resolve().parent==OUT.resolve()
    if f.exists():
        assert file_sha(f)==s['sha256'];f.unlink()
assert all(not (OUT/s['name']).exists() for s in data['entries'])
total=sum(s['bytes'] for s in data['entries'])
stamp=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M')
note=f"""
### Phase 3179.1 归档、回放和清理核对 [{stamp}]

三项运行分别通过 vaw_state_colour.py、vegetable_process_colour.py、carrot_tissue_colour.py 的 freeze 与 run_routine_test.py，复核源论文、test_fresh_identity.cjs 点击值和无匹配搜索。中心逐件读回 24、22、23 个文件，均待科学审核。[阶段总结](../../../tests/gpt5/result/routine-work/run-tp58ect1/物品颜色与选词电路-阶段总结.md) · [同名状态逐组证据](../../../tests/gpt5/result/routine-work/run-8kj3afpq/cells.jsonl)。已按列名、大小、原作者版本及 SHA-256 清理两份可重建的 VAW 训练下载，释放 {total:,} 字节，清单在 tests/gpt5/result/vaw_state_colour_v1/train-cleanup.json。原有校准、测试资料、逐实例证据、反例和模型原场继续保留。
"""
append_note('\n'+note, '### Phase 3179.1 归档、回放和清理核对')
print(total)
