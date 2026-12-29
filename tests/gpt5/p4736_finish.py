from p4736_predict import *
import json
def finish():
    check_write(R,1<<28)
    out=dict(phase=4736,offline=True,time=time.strftime('%F %T'),models={},command='After verifying snapshots: p4736_panel.py seal, p4736_run.py serial; local rescore: p4736_score.py, p4736_check.py, p4736_plot.py, p4736_finish.py. Use the same venv and PYTHONPATH=repo. Never overwrite a sealed panel.')
    ci=['### 按物体重抽样的校正区间','', '正值为联合剂量较该对照减少的误差。320物 × 两新问，每个物体两题等权。','',
        '|模型|置零|仅预测激活|固定 J|错配 J|','|---|---|---|---|---|']
    full=['### 两新问与探索子组','', 'correct 为十一色内候选命中，first 为全词表第一项命中参考 token。改变、救回和新增以自然首项为参照，含原答错的题。','',
        '|模型/组|题|correct/first|置零 E|仅 z|联合|固定 J|错配 J|联合减误 %|置零改变|联合救回/新增|','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|']
    signs=['### Up 符号与分支干预','', '平衡命中率为两侧召回率的平均，缺一侧记无。临界分组只用于评分。','',
        '|模型/组|正/总|嵌入 %|hs8 %|hs14 %|双遮变号|沿轴后|正交后|随机后|全部后|反向后|沿轴救回/新增|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    with (R/'case_results.jsonl').open('wb') as file:
        for tag in MODELS:
            v=read(R/f'{tag}_results.json');c=read(R/f'{tag}_check.json')
            assert max(v['checks'].values())<.01 and max(c['error'].values())<.01
            out['models'][tag]=dict(verified=max(v['checks'].values()),primary=v['primary'],pass_list=[k for k,x in v['primary'].items()if x[1]>0],plan=read(R/tag/'plan.json'))
            ci.append('|'+tag+'|'+'|'.join(f'{x:+.5g} [{l:+.5g}, {h:+.5g}]' for x,l,h in v['primary'].values())+'|')
            for lab,q in v['sets'].items():
                b=q['arms'];j=b['joint'];z=b['zero'];prefix=f"|{tag}/{lab}|"
                full.append(prefix+f"{q['n']}|{q['correct']}/{q['first']}|"+'|'.join(f"{b[k]['E']:.5f}" for k in ['zero','z14','joint','fixedJ','wrongJ'])+f"|{100*j['gain']:+.2f}|{z['change']}|{j['saved']}/{j['hurt']}|")
                signs.append(prefix+f"{q['positive']}/{q['n']}|"+'|'.join('无'if x['bal']is None else f"{100*x['bal']:.2f}" for x in q['pred'].values())+'|'+'|'.join(str(b[k]['flip'])for k in ['NR','axis','perp','rand','whole','minusAxis'])+f"|{b['axis']['recover']}/{b['axis']['harm']}|")
            cases=R/f'{tag}_cases.jsonl'
            ls=cases.read_bytes().splitlines()
            assert len(ls)==963
            for i,line in enumerate(ls):
                r=json.loads(line);assert r['model']==tag and r['row']==i and len(r['arms'])==32
                file.write(line+b'\n')
    (R/'tables.md').write_text('\n'.join(ci+['']+full+['']+signs)+'\n','utf8')
    write(R/'conclusion.json',out)
    files=[p for p in R.rglob('*') if p.is_file()and p.name!='final.json'and not p.name.endswith('_cases.jsonl')]+list(src.glob('p4736*.*'))
    write(R/'final.json',dict(sha256={str(f.relative_to(ROOT)):sha(f) for f in files}))
    print(len(files),'files, 2889 rows')
    for tag in MODELS:
        p=R/f'{tag}_cases.jsonl'
        if p.resolve()==ROOT.resolve()/'tests/gpt5/result/p4736'/p.name:p.unlink()
if __name__=='__main__':finish()
