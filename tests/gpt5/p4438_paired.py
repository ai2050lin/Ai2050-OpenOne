import sys, time, json, traceback, shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client, runtime_identity, digest, file_sha, save, validate_plan
from deploy.storage_policy import check_write,checked_dir
START=time.monotonic()
BASE=ROOT/'tests/gpt5/result'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def step(s,i,n):
    d=time.monotonic()-START
    line=f'{s} {i}/{n} elapsed={d:.1f}s ETA={d*(n-i)/max(i,1):.1f}s'
    print(line,flush=True)
    with (OUT/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)

"""CPU audit of exposed Qwen same-row dissociation in archived pre-output head and MLP values. No new model observations."""
import itertools
import numpy as np
from tools.provenance import provenance
from collections import Counter, defaultdict



def pool():
    src=BASE/'p4438/guards'
    p=read(src/'server-receipt.json')
    assert p['readback_verified'] and p['archive_state']=='server_verified'
    a=next(a for a in p['artifacts'] if a['name']=='objects.json')
    assert file_sha(src/'objects.json')==a['sha256']
    return dict(run=p['run_id'],sha256=a['sha256'])

def review(src,f):
    marker=pool()
    inventory=read(BASE/'p4438/guards/objects.json')
    cfg=read(src/'protocol.json')['analysis']['selection']
    ids=cfg['units']
    units=ids['gp']+ids['g5']
    heads=[(layer,h['head']) for layer in ids['head_layers'] for h in ids['fold0']['heads'] if h['layer']==layer]
    assert len(heads)==8
    qs=[json.loads(s) for s in (src/'questions.jsonl').read_text(encoding='utf8').splitlines()]
    idx={q['case_id']:i for i,q in enumerate(qs)}
    assert len(idx)==len(qs)==390
    groups=defaultdict(list)
    for r in inventory['objects']:
        if r['status']!='strict':continue
        i,j=[idx[t] for t in r['cases']]
        assert qs[i]['frame']==0 and qs[j]['frame']==1 and qs[i]['family_id']==qs[j]['family_id']
        key=(r['label'],len(qs[i]['span']),len(qs[j]['span']))
        groups[key].append((i,j))
    groups={k:v for k,v in groups.items() if len(v)>=3}
    arms=['sham@0','cut@40','rnd1@40','rnd2@40']
    order=read(src/'arm-names.json')
    with np.load(src/'scan-raw.npz') as z:
        sham_kl=float(z['kl'][order.index('sham@0')].max())
        assert sham_kl<=.02
        scores=z['scores'].astype(np.float64)
    n=sum(len(g) for g in groups.values())
    assert n and all(len(v)>=3 for v in groups.values())
    step('groups',1,6)
    def center(x):
        y=x-x.mean(0)
        return y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1.e-30)
    predictions={}; summary={}; selection={}
    def best(m):
        return np.where((m==m.max(1,keepdims=True)).sum(1)==1,m.argmax(1),-1)
    with np.load(src/'mech-raw.npz',allow_pickle=False) as z:
        for a,arm in enumerate(arms):
            x=z[arm].astype(np.float64)
            assert x.shape==(390,len(units)+8*128) and np.isfinite(x).all()
            start=len(units)
            # Equal-weight heads, each centred and normalised within its query frame.
            matrices={f'B{b}H{h}':x[:,start+t*128:start+(t+1)*128] for t,(b,h) in enumerate(heads)}
            matrices['B34']=x[:,np.unique(units,return_index=True)[1]]
            matrices['scores']=scores[order.index(arm)]
            result=defaultdict(lambda:[0,0])
            for k,sub in groups.items():
                ii,jj=np.array(sub).T
                size=len(sub)
                sims={name:center(y[ii])@center(y[jj]).T for name,y in matrices.items()}
                sims['heads']=sum(list(sims.values())[:8])/8
                for name,m in sims.items():
                    forward,back=best(m),best(m.T)
                    result[name][0]+=int((forward==np.arange(size)).sum())
                    result[name][1]+=int((back==np.arange(size)).sum())
                    selection.setdefault(k,{})[arm+'/'+name]=forward
                    for rows,other,ident in [(ii,jj,forward),(jj,ii,back)]:
                        for position,r in enumerate(rows):
                            t=ident[position]
                            predictions.setdefault(r,{})[arm+'/'+name]=qs[other[t]]['family_id'] if t>=0 else None
            summary[arm]=dict(result)
            step(arm,a+2,6)


    tables={}
    def word(i):
        return tuple(qs[i]['input_ids'][l] for l in qs[i]['span'])
    def hit(i,arm):
        values=scores[order.index(arm),i]
        k=cfg['colors'].index(qs[i]['expected'])
        return bool(values[k]>np.delete(values,k).max())
    by=defaultdict(dict)
    for arm in arms:
        table=Counter()
        for k,g in groups.items():
            for i,j in g:
                key=qs[i]['family_id']
                ident=all(predictions[x][arm+'/heads']==key for x in (i,j))
                both=hit(i,arm) and hit(j,arm)
                val=dict(heads_both=ident,colour_both=both,word_match=word(i)==word(j) and sum(word(i)==word(y) for x,y in g)==1,
                         B34_both=all(predictions[x][arm+'/B34']==key for x in (i,j)))
                by[i][arm]=by[j][arm]=val
                table['heads_and_colour' if ident and both else 'heads_only' if ident else 'colour_only' if both else 'neither']+=1
                table['unique_literal_match']+=int(val['word_match'])
                table['unique_units_both']+=int(val['B34_both'])
                table['unique_units_only']+=int(val['B34_both'] and not both)
                if all(hit(v,'sham@0') for v in (i,j)) and ident and not both:table['sham_pass_then_colour_fail_id_intact']+=1
        tables[arm]=dict(table)
    for i,q in enumerate(qs):
        print(json.dumps(dict(case_id=q['case_id'],family=q['family_id'],noun=q['noun'],frame=q['frame'],
            pairs=by.get(i)),ensure_ascii=False),file=f)
    step('paired',6,6)
    return dict(provenance=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4438,tool='p4438_paired'),
        units=sorted(set(units)),matched=n,inventory=marker,results=tables,
        unit_hits={a:summary[a]['B34'] for a in arms},limitations='Exposure, orthographic confound, post-selection, same labels and lengths. Matching and answering are distinct, no evidence of weight addresses or no effect.')
def main():
    global OUT
    src=BASE/'routine-work/run-zun81ecs'
    OUT=BASE/'p4438'/'paired'
    check_write(OUT,40*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    sid=par['run_id']
    title='同一物名身份双向可辨但颜色错误的成对计数'
    crit=('Post-hoc exposed fixed strict pool. Match both ways in each arm. Count objects with both identity hits, both original group answers and intersection. Require both score wins under sham for strict losses. Include exact-token comparator, B34 native ID deduplication. Identifiable with failed answers refutes adequacy of matching as success criterion.')
    plan.update(title='P4438 '+title,objective=title,criteria=crit,
        hypothesis='物名可辨即足以保证这两问颜色正确。',principle='同物同臂配对，保留无操作对照并合并重复单元。',alternatives='只匹配词面，身份与答案可分离。',
        analysis=dict(method_version='p4438-paired-v1',code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(inventory=pool(),source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[1]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4438-paired-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','核对同一物体双向身份匹配与双问颜色的交集，并消除 64 列中重复单元的加权及同词捷径。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode="analysis_only"))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.jsonl',OUT/'questions.jsonl')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.jsonl','conclusion.json','case_results.jsonl','arm-names.json','scan-raw.npz','mech-raw.npz']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
        with (OUT/'case_results.jsonl').open('w',encoding='utf8') as f:
            report=review(src,f)
        json.dumps(report,allow_nan=False)
        status='completed'
    except BaseException:
        report=dict(error=traceback.format_exc())
        print(report,flush=True)
        raise
    finally:
        step(status,1,1)
        save(OUT/'conclusion.json',report)
        roles={'protocol.json':'protocol','questions.jsonl':'questions','test.py':'script','reproducibility.json':'reproducibility',
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report.get('lock',report),ensure_ascii=False)[:8000])
        save(OUT/'server-receipt.json',receipt)
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
