"""Local evidence index. All arrays indexed using zero-based positions."""
from p4717_score import *
import json
def pct(x):return '%.2f [%.2f, %.2f]'%tuple(np.array(x)*100)
def finish():
    check_write(R,1<<28)
    report=['# P4717 数值附录','', '所有区间均按接收者对重抽 4000 次，取 98.33% 区间。下表得分单位为 %，得分差单位为百分点。每格固定四个供体，模型、颜色和物序不视作独立重复。']
    main={}
    groups=read(R/'groups.json')
    with (R/'case_results.jsonl').open('w',encoding='utf8') as stream:
        def record(**kw):
            stream.write(json.dumps(kw,ensure_ascii=False,allow_nan=False)+'\n')
        for tag in MODELS:
            path=verify(tag)
            doc=read(R/f'{tag}.json')
            s=read(R/f'{tag}_score.json')
            ck=read(R/f'{tag}_audit.json')['checks']
            assert len(ck)==178 and max(ck.values())<.005
            a=s['cells'][1][2]
            main[tag]=dict(checks=len(ck),maxerr=max(ck.values()),stable=s['stable'],natural=s['natural'],primary=a,examples=s['sample'][1],contrast=s['predContrast'])
            report+=['',f'## {tag}','','旧组用于训练，上轮组可诊断迁移，独立组首次使用。新句 × 独立为主检验。','','|句式和组|共同方向相对零响应|半量|仅 V|仅 QK|错物|乱序|','|---|---|---|---|---|---|---|']
            rows=[]
            for j,n in enumerate(['旧句','新句']):
                f=path/f'frame{j}.npz';y=dict(np.load(f));rel=str(f.relative_to(R).as_posix())
                assert y['full'].shape==(80,2,3,4,2,11)
                if not j:
                    for i,item in enumerate(doc['aux']):
                        idx=[i//4,i//2%2,i%2]
                        record(model=tag,**item,source=rel,idx=idx,array='single',scores=y['single'][tuple(idx)].tolist())
                for item in doc['rows'][j*344:(j+1)*344]:
                    assert item['frame']==j
                    i=item['i']
                    if i<N:
                        idx=[i,item['rev'],item['q']]
                        record(model=tag,**item,source=rel,array='natural',idx=idx,scores=y['natural'][tuple(idx)].tolist())
                    else:
                        record(model=tag,**item,source=rel,array='offsets',blockRange=[14,25],bank=(i-N)//4,donor=(i-N)%4)
                for i in range(N):
                    for rev in range(2):
                        record(model=tag,frame=j,receiver=groups[i][::1-2*rev],source=rel,idx=[i,rev],arrays=['mid','common','full','half','reverse','wrong','noise','V','QK','anchor'],remainingAxes='mid: color; common: bank,sign,color; others: bank,donor,sign,color',sign=[-.25,.25],donorGroups='groups.json[80:92] reshape 3x4')
                for u,g in enumerate(['旧组','上轮组','独立组']):
                    d=s['cells'][j][u]
                    rows.append((n+g,d))
                    report.append('|'+n+g+'|'+'|'.join(pct(d['rescue'][k])for k in ['commonR','half','V','QK','wrong','noise'])+'|')
            for field,keys,title in [('pred',['word','embed','h8','h14','raw14','shift','interactionShare'],'交互预报与交互占总能量比例'),('interaction',['half','V','QK','anchor','additive','doubleHalf'],'仅考察双中心化交互的干预恢复'),('rescue',['VAdv','noiseAdv','wrongAdv','reverse','additive','doubleHalf'],'前三列为 V 减 QK、半量减乱序、半量减错物，后三列为反向、加性及半量外推')]:
                report+=['','### '+title,'','|条件|'+'|'.join(keys)+'|','|---'*(1+len(keys))+'|']
                report+=['|'+k+'|'+'|'.join(pct(v[field][m])for m in keys)+'|'for k,v in rows]
            report+=['','主格 hs14 相对各基线的差值（百分点）  '+ '，'.join(k+' '+pct(a['pred'][k])for k in ['wordAdv','embedAdv','rawAdv','shiftAdv']),'','原四格 hs14 配对变化（换供体、换句式及差上差，百分点）  '+'，'.join(k+' '+pct(v)for k,v in s['predContrast'].items()),'','原四格半量救援配对变化（百分点）  '+'，'.join(k+' '+pct(v)for k,v in s['rescueContrast'].items())]
    write(R/'conclusion.json',dict(scope='local, receiver-pair bootstrap, fixed donors',models=main))
    (R/'appendix.md').write_text('\n'.join(report)+'\n','utf8')
    files=[f for f in R.rglob('*')if f.is_file()and f!=R/'final.json']+list((ROOT/'tests/gpt5').glob('p4717_*.py'))
    write(R/'final.json',{str(f.relative_to(ROOT)):sha(f)for f in sorted(files)})
    old.verify(R/'final.json')
    print('verified',len(files),sum(f.stat().st_size for f in files),sum(1 for _ in (R/'case_results.jsonl').open(encoding='utf8')))
if __name__=='__main__':finish()
