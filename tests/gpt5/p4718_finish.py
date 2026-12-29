from p4718_score import *
import json
def row(items):
    return '|'+'|'.join(str(v)for v in items)+'|'
def hdr(line):return ['',row(line.split()),'|---'*len(line.split())+'|']
def fmt(x,scale=100):
    return ('%.3f [%.3f, %.3f]' if scale==1 else '%.2f [%.2f, %.2f]')%tuple(scale*np.array(x))
def finish():
    check_write(R,1<<28)
    table=['# 分路干预与封存预报明细','','F0 字母，F1 同前文直问物名，F2 去字母。方向与路径余弦无单位，减误和撤除损失为百分数。增益为单独拟合的十一色向量范数。重抽区间以固定供体下的接收者对为单位。']
    meta=dict(phase=4718,offline=True,commitBase='4cf790797bfc30ef4e8554fbc570b4892d730df6',scripts='local uncommitted research, hashes in final.json',models={})
    with (R/'case_results.jsonl').open('w',encoding='utf8')as out:
        def record(**x):out.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
        for tag in MODELS:
            f=verify(tag)
            a=dict(np.load(f/'test.npz'));d=read(R/f'{tag}.json')
            s=read(R/f'{tag}_score.json');t1=read(R/f'{tag}_turn.json')
            audit=read(R/f'{tag}_audit.json')['checks'];assert len(audit)==207
            meta['models'][tag]=dict(verification=max(audit.values()),stable=s['stable'],cells=[dict(hits=c['hits'],all4=c['all4'],rescue=c['causal']['passed'],forecast={k:[c[k][m+'Pass']for m in ['direction','gain','interaction']]for k in ['V','QK']})for c in s['cells']],score=tag+'_score.json',plan=read(f/'plan.json'))
            src='cross/'+tag[0]+'/test.npz'
            for i,v in enumerate(d['aux']):
                idx=[i//4,i//2%2,i%2]
                record(model=tag,source=src,**v,idx=idx,array='single',output=a['single'][tuple(idx)].tolist())
            for v in d['rows']:
                if v['i']>=N:
                    record(model=tag,source=src,**v,array='offsets',donor=v['i']-N)
                else:
                    idx=[v[k]for k in ['frame','i','rev','q']]
                    record(model=tag,source=src,**v,idx=idx,array='natural',output=a['natural'][tuple(idx)].tolist())
                    if v['q']==0:
                        record(model=tag,source=src,idx=idx[:-1],arms=read(f/'arms.json')['arms'],axes='frame,pair,rev,donor,sign,color',sign=[-.25,.25],donorStart=80,commonAxes='frame,pair,rev,sign,color',mean='common',forecast='cross/'+tag[0]+'/forecast.npz',forecastAxes='method,frame,pair,rev,donor,V or QK,11 signed coordinates + norm')
            table+=['','## '+tag,'','### 等幅交叉及原长对照，98.33% 区间']+hdr('路径 F0 F1 F2')
            for k in ['Q','K','V','QK','KV','QV','half','wrong','noise','QDrop','KDrop','VDrop','VAdv','add','interactionAdd','naturalV','naturalQK','intQK','intKV','intQV','triple']:
                table.append(row([k]+[fmt(c['causal'][k])for c in s['cells']]))
            table+=['','Drop 为撤除单路的相对损失，VAdv 为 V 减 QK 的百分点差。natural 指原长。int 与 triple 为二阶和三阶交互范数除以三路合用响应范数。','', '### 有符号响应预报，99.17% 区间']+hdr('语境 路径 方法 方向余弦 增益减误 向量减误 双中心化交互减误')
            for j,c in enumerate(s['cells']):
                for k in ['V','QK']:
                    for m in methods:
                        h=c[k][m]
                        table.append(row([j,k,m,fmt(h['direction'],1)]+[fmt(h[key])for key in ['gain','vector','interaction']]))
            table+=['','### 末位响应方向，98.33% 区间']+hdr('路径 语境 B19 B25 末层 输出 改向占变化平方')
            for k,vals in s['angle'].items():
                for i,z in enumerate(vals):
                    table.append(row([k,['01','12','02'][i]]+[fmt(z['depth'][l],1)for l in [5,11,-1]]+[fmt(z['output'],1),fmt(t1[k]['pairs'][i]['turned'])]))
    table+=['','## 复算文件','','保留封存清单、各模型输入及 cross 下的计划、时间日志、预测、自然状态核与干预结果用于复算。test.npz 的 depth 存末位响应 Gram，轴见 arms.json。各模型 score、audit、turn 为数值结果。case_results.jsonl 中物名和模型输入可回查原生词元与逐项读数。']
    write(R/'conclusion.json',meta)
    (R/'appendix.md').write_text('\n'.join(table)+'\n','utf8')
    files=[f for f in R.rglob('*')if f.is_file()and f!=R/'final.json']+list((ROOT/'tests/gpt5').glob('p4718_*.py'))
    write(R/'final.json',{str(f.relative_to(ROOT)):sha(f)for f in sorted(files)})
    old.verify(R/'final.json')
    print('verified',len(files),sum(f.stat().st_size for f in files),sum(1 for _ in (R/'case_results.jsonl').open(encoding='utf8')))
if __name__=='__main__':finish()
