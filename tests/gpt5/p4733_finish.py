"""Rebuild the human-readable case ledger, tables and local checksums without a GPU."""
from p4733_cases import *
import time
def finish():
    check_write(R,1<<28)
    rec=dict(phase=4733,when=time.strftime('%F %T'),status='local only, no centre',units='mean difference in centered 11-logit squared error (positive helps), 99.5833% genus bootstrap CI',models={},limitations=['Historic entities, transfer from food to flower, not blind species','All-genera endpoints include wrong original answers','Last-position interventions only. Paired common C uses actual activations.'])
    table=['### 四项预设比较','', '|模型|选头双遮−匹配双遮|选头双遮−补前三|共同项−补异名差分|训练均值−hs14预测|','|---|---|---|---|---|']
    detail=['### 分域与合格组','','误差 E 按题取均值。降幅均以列中箭头左项为基线，负值表示恶化。食物的差分对为同物皮肉。','',
    '|模型/组|题|原答十一色/全词表命中|三关 E|其余29关 E|全32关 E|C 的 E|C→加异名差分 %|C→加预测差分 %|预测相对训练均值 %|','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for tag in MODELS:
        a=read(R/f'{tag}_results.json');q=read(R/f'{tag}_audit.json')
        assert max(q.values())<.01
        rec['models'][tag]=dict(cells=a['cells'],primary=a['primary'],passed=[k for k,v in a['primary'].items() if v[1]>0],eligible=a['masks']['eligible']['n4'],arms=len(a['labels']),audit_max=max(q.values()))
        table.append('|'+tag+'|'+'|'.join(f'{m:+.4g} [{l:+.4g}, {h:+.4g}]' for m,l,h in a['primary'].values())+'|')
        for key,v in a['masks'].items():
            if not v['n']:continue
            b=v['arms'];f=v['recover'];w=b['cut0']
            detail.append(f"|{tag}/{key}|{v['n']}|{w['correct']}/{w['full']}|"+'|'.join(f"{b[k]['E']:.5g}" for k in ('cut7','rest','all32','C'))+'|'+'|'.join(f"{f[k]:+.3g}"for k in ('C_altD','C_h14','pred_h14'))+'|')
    (R/'tables.md').write_text('\n'.join(table+['','各比较单位为 E 差，按属等权。方括号内为校正区间。','']+detail)+'\n','utf8')
    parts=[R/f'{tag}_cases.jsonl'for tag in MODELS]
    target=R/'case_results.jsonl'
    if all(f.exists()for f in parts):
        body=b''.join(f.read_bytes() for f in parts)
        assert len(body.splitlines())==3180
        target.write_bytes(body)
        assert target.read_bytes()==body
        for f in parts:
            assert f.resolve().parent==R.resolve()
            f.unlink()
    with target.open(encoding='utf8')as h:
        for tag in MODELS:
            for i in range(1060):
                d=json.loads(next(h))
                assert (d['run'],d['row'])==(tag,i)and len(d['case'])==rec['models'][tag]['arms']
        assert not h.read()
    write(R/'conclusion.json',rec)
    files=[f for f in R.rglob('*') if f.is_file() and f.name!='final.json']+list(src.glob('p4733*.py'))
    write(R/'final.json',dict(command='python tests/gpt5/p4733_stream.py serial (sealed empty output folders only); CPU p4733_score.py, p4733_audit.py, p4733_cases.py, p4733_plot.py, p4733_finish.py',sha256={str(f.relative_to(ROOT)):sha(f)for f in files}))
    print(len(files),'files',rec['when'])
if __name__=='__main__':finish()
