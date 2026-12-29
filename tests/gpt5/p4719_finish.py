from p4719_score import *
import json,subprocess
def cell(x,f=1):
    return '%.4f [%.4f, %.4f]'%tuple(f*np.array(x))
def row(v):return '|'+'|'.join(map(str,v))+'|'
def head(s):return ['',row(s.split()),'|---'*len(s.split())+'|']
def finish():
    check_write(R,1<<27)
    gs=read(R/'pairs.json');n=2*len(gs)
    meta=dict(phase=4719,base=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],text=True).strip(),offline=True,models={},initial='cross B14 index offset fixed before intervention, initial/q forecast compared with rerun',artifacts='input names and ids, seal, measured contrasts, forecast, arm definitions, receiver and donor results, paired summary and figures retained locally')
    lines=['# P4719 数据附录','','F0 字母指代，F1 同前文直问，F2 去字母直问。相对误差与幅度比均以同路自身分配为参照。误差 0.1 表示相对误差范数 10%。区间为双侧 98.33%，不作全表多重校正。曲线分析固定四供体按接收对重抽，名称分析同时按物种对重抽。']
    with (R/'case_results.jsonl').open('w',encoding='utf8')as stream:
        def record(**kw):stream.write(json.dumps(kw,ensure_ascii=False,allow_nan=False)+'\n')
        for tag in MODELS:
            f=verify(tag)
            z=dict(np.load(f/'test.npz'));d=read(R/f'{tag}.json');s=read(R/f'{tag}_score.json')
            diag=read(R/f'{tag}_diagnostics.json');alt=read(R/f'{tag}_specificity.json')
            err=read(R/f'{tag}_audit.json')['checks']
            assert max(err.values())<.005 and len(err)>=210
            src='cross/'+tag[0]+'/test.npz'
            main=s['routes']['V'][0]
            rep=R/'replication'
            b=read(rep/f'{tag}_score.json');doc=read(rep/f'{tag}.json')
            bc=read(rep/f'{tag}_audit.json')['checks']
            assert len(bc)==49 and max(bc.values())<.005
            original=read(rep/f'{tag}_retrospective.json')
            meta['models'][tag]=dict(run=read(f/'plan.json'),checks=len(err),maxerr=max(err.values()),effect={k:main[k]['error']for k in ['Q','reverse']},exceeds10={k:main[k]['error'][1]>.1 for k in ['Q','reverse']},identity=s['match']['diff'],strict=s['strict'],semanticEligible=s['strict']>=20,initialForecast="WITHDRAWN padded positions; ignore original cross/*/forecast.npz and original *_score.json pred and sample.forecast",replicationChecks=len(bc),replicationMatch=b['match'],forecast=b['pred']['alias'],replicationStrict=b['strict'])
            for i,v in enumerate(d['rows']):
                idx=[v[k]for k in ('frame','i','rev','q')]
                record(model=tag,**v,source=src,array='natural',idx=idx,scores=z['natural'][tuple(idx)].tolist())
                if not v['q']:
                    record(model=tag,source=src,array='grid',receiver=idx[:-1],axes='route,profile,frame,pair,rev,donor,sign,color',sign=[-.25,.25],sourceDonors='../p4718/groups.json last four',common='common[frame,pair,rev,sign,color]')
                    if not v['frame']:
                        record(model=tag,source=src,array='plant',receiver=idx[1:3],axes='pair,rev,nameType,species,sign,color',sign=[-.25,.25],species='pairs.json flattened',retrospective='replication/cross/'+tag[0]+'/repaired.npz')
            for j,v in enumerate(d['donors']):
                record(model=tag,**v,source=src,array='donorScores',idx=j,scores=z['donorScores'][j].tolist())
            for j,v in enumerate(d['aux']):
                record(model=tag,**v,source=src,array='donorScores',idx=2*n*2+24+j,scores=z['donorScores'][-2*n+j].tolist())
            lines+=['','## '+tag,'','### 层间幅度交换']+head('路径 场景 分配 相对误差 输出幅度比 输出余弦')
            for k,cells in s['routes'].items():
                for j,c in enumerate(cells):
                    for key,r in c.items():lines.append(row([k,j,key]+[cell(r[h])for h in ('error','gain','direction')]))
            lines+=['','### 同一操作跨问法的响应余弦']+head('路径 分配 场景 B19 B25 末层 输出')
            for k,curves in s['angle'].items():
                for i,cp in enumerate(curves):
                    for j,p in enumerate(cp):
                        lines.append(row([k,['K','V','Q','倒序'][i],['01','12','02'][j]]+[cell(p['depth'][l])for l in [5,11,-1]]+[cell(p['output'])]))
            lines+=['','### 供体别名和错物']+head('条件 比较数 余弦或差')
            for k in ['true','wrong','diff','other']:
                lines.append(row([k,16 if k=='other' else 28,cell(s['match'][k])]))
            for k,u in alt.items():
                if isinstance(u,dict):
                    lines.append(row([k,u['count'],cell(u['diff'])if u['diff']else '不足']))
            lines+=['','other 去蔷薇科，genus 同属，length 两种名称各等长，noTrigram 去跨名连续三字母重合，noCue 排除一组颜色相关词，projected 投影掉目录花色相对其他十色的方向，withinPair 为两种命名的物种间差向量余弦。后六项为探索诊断。','', '### 各供体对原始差值']+head('编号 科 物种一 物种二 余弦差')
            for j,(l,r)in enumerate(gs):
                lines.append(row([j,l['family'],' / '.join(l['names']),' / '.join(r['names']),round(alt['rawPair'][j],5)]))
            bs='replication/'+src
            with np.load(R/bs)as values:
                for j,v in enumerate(doc['donors']+doc['aux']):
                    ix=j if j<len(doc['donors'])else j+24
                    record(model=tag,**v,source=bs,array='donorScores',idx=ix,scores=values['donorScores'][ix].tolist())
                for v in doc['rows']:
                    idx=[v['i'],v['rev'],v['q']]
                    record(model=tag,**v,source=bs,array='natural',idx=idx,scores=values['natural'][tuple(idx)].tolist())
                    if not v['q']:record(model=tag,source=bs,array='plant',receiver=idx[:2],axes='pair,rev,nameType,species,sign,color',sign=[-.25,.25],species='replication/pairs.json flattened',forecast='replication/cross/'+tag[0]+'/forecast.npz')
            lines+=['','### 修正后首批回顾（原始预报作废）']+head('命名 方法 方向余弦 范数减误%')
            for k,v in original['pred'].items():
                for m in [*methods,'mean']:
                    lines.append(row([k,m,cell(v[m]['direction']),cell(v[m]['strength'],100)]))
            lines+=['','### 另 15 对新供体的提前预测与错配']+head('命名 方法 方向余弦 范数减误%')
            for k,v in b['pred'].items():
                for m in [*methods,'mean']:
                    lines.append(row([k,m,cell(v[m]['direction']),cell(v[m]['strength'],100)]))
            lines+=['','新组的 [封存评分](replication/'+tag+'_score.json) 与 [词元及预报审计](replication/'+tag+'_audit.json) 为准。首批原始预测的嵌入、hs8、hs14 各项撤销，仅保留作故障依据。下列首批评分只用非预测部分。']
            lines+=['','预测文件及数值结果请查 ['+tag+' 评分]('+tag+'_score.json)、[配对检查]('+tag+'_audit.json)、[补充诊断]('+tag+'_diagnostics.json)、[语义对照]('+tag+'_specificity.json)。']
    lines+=['','## 文件说明','','原始模型输入、目录字段、冻结清单、预测、各臂结果与响应 Gram 作为复核证据保留。test.npz 的 grid 轴为输入路径、分配、语境、接收对、物序、供体、步长正负、颜色。depth 轴为层、路径、前四种分配、三对角及三非对角内积、供体、接收对与物序。首次失败的初始清单与原脚本在 initial 下，旧清单中 p4719_run.py 对应备份。']
    write(R/'conclusion.json',meta)
    (R/'appendix.md').write_text('\n'.join(lines)+'\n','utf8')
    files=[f for f in R.rglob('*')if f.is_file()and f!=R/'final.json']+list((ROOT/'tests/gpt5').glob('p4719*.py'))
    write(R/'final.json',{str(f.relative_to(ROOT)):sha(f)for f in sorted(files)})
    old.verify(R/'final.json')
    print('verified',len(files),sum(f.stat().st_size for f in files),sum(1 for _ in (R/'case_results.jsonl').open(encoding='utf8')))
if __name__=='__main__':finish()
