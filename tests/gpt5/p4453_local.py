"""Colour-part additivity on the frozen P4440 material. No model calls or archive writes.
'check' uses protocol metadata only and requests a distinct duplicate search.
'local' requires a reviewed receipt, 'verify' rechecks saved evidence.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import argparse, json, time, traceback, shutil
from datetime import datetime
from pathlib import Path
from collections import Counter
import numpy as np
import p4453_pairs as alg
import p4447_additive as dp
import p4447_conflicts as layout
import p4443_restore as archive
from p4443_restore import BASE, read, save, digest, file_sha, need, check_write, freeze, Client
from deploy.test_archive_client import runtime_identity, validate_plan

HERE=Path(__file__).resolve().parent
OUT=BASE/'p4453'
SOURCE=BASE/'routine-work/run-ha0p98yt'
PLAN=OUT/'plan.json'
PF=OUT/'preflight.json'
DEST=OUT/'local'
CODE=[Path(v).resolve() for v in (__file__,alg.__file__,dp.__file__,layout.__file__,archive.__file__)]
NOTE='User requested local continuation without centre archiving. No registration, upload, new acquisition or edit. Exposed material.'
RULE=('Fixed questions and full vocabulary winners. Two forms x NP/PN separately. '
      'Primary descriptive panel: distinct 7. Report pilot 4, variable 6, same 3, pilot+distinct 11 and all 20 separately. '
      'Necessary and sufficient ordering for additive winner scores. Test assigned gold, emitted canonical colour, '
      'pooled 11 logsumexp colour winners and raw token IDs separately, also all unique token IDs. '
      'Strict maxima only. Missing and ties excluded from order constraints and counted, never successes. '
      'Any directed cycle refutes exact strict additivity for that panel and representation only. '
      'No pooling across cues. Include exact minimum errors and constructed colour order. '
      'Group-score contrast diagnostic: maximum 2x2x2 alternating sum over noun pairs, roles and colour pairs, '
      'also matched noun-token length. Absolute gap /8 lower bounds worst logit error even allowing prompt offsets. '
      'Nonzero addresses saved score identity only. Report centered group RMSE and predict one part from the OTHER '
      'observed part plus mean skin-flesh shift from other genera, vs copy and anonymous shift. Both directions. '
      'All answer residual layers 0..40: same shifts on BF16 states. Relative RMSE vs copy, descriptive variance '
      'within noun length. Report all, no selection. Verify existing O input widths. Exploratory only. '
      'No factual, storage, intervention or independent validation claims. CPU 300s and disk 128MiB.')

def protocol():
    ref=read(BASE/'p4440/local-check.json')
    need(file_sha(BASE/'p4440/local-check.json')=='e1b2e1e73cef5e304f111ebc27e72b6cec9bba1a5feb638663c508d2a47ddae6','source identity')
    src=read(BASE/'p4440/food.plan.json')
    need(digest(src)==ref['plan'] and ref['sha256']['test.py']==file_sha(HERE/'p4440_order.py'),'capture code')
    code={x.name:file_sha(x) for x in CODE}
    a=dict(method_version='p4453-within-condition-order-v1',code_sha256=digest(code),scoring_sha256=digest(RULE),
           selection=dict(source=ref['run'],source_plan=ref['plan'],source_sha256=ref['sha256'],
               scripts=code,runtime=digest(runtime_identity()),scope=NOTE),
           required_artifact_roles=['case_results','native_field'])
    p={k:src[k] for k in ('schema','kind','domains','family_ids','dataset','acquisition')}
    p.update(title='P4453 物体与部位相加能否解释颜色赢家及分数',objective='分开核算参考色、首词、色组和同长度残差的可加性。',
       hypothesis='每个固定句框和次序下，同一部位偏好顺序可解释全部严格颜色赢家。',
       alternatives='颜色环、词形混合、对象特有的部位偏移、长度依赖、非颜色输出。',
       principle='精确排序上界、循环证书、跨属偏移迁移、同长度交互残差，复用已见输入。',criteria=RULE,analysis=a)
    need(validate_plan(src)[0]==validate_plan(p)[0],'new acquisition')
    return p

def check(token):
    p=protocol()
    freeze(PLAN,p)
    need(not PF.exists(),'review existing receipt')
    pf=Client(token_file=token).preflight(p)
    save(PF,pf)
    print(pf['preflight_id'],pf['plan_sha256'],len(pf['matches']),len(pf['historical_matches']))
    for m in pf['matches']:
        if set(m['reasons']) & {'same_acquisition_key','same_analysis_key'}:
            print(m['run_id'],m['state'],m['title'],m['reasons'])

def inputs(chosen):
    p,pf=protocol(),read(PF)
    need(p==read(PLAN) and digest(p)==pf['plan_sha256'] and chosen==pf['preflight_id'] and
         validate_plan(p)==(pf['acquisition_key'],pf['analysis_key']),'preflight or code mismatch')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ['running','completed']
                 for m in pf['matches']),'duplicate analysis')
    need(file_sha(archive.OUT/'p4440-inventory.json')=='ea802e628edca0c597ce6e79900a1cf35d6d20550078e2db7ed0b4a814429cd1','inventory changed')
    root,_,spec,meta=archive.inventory('p4440')
    need(root==SOURCE and spec==read(root/archive.MANIFEST) and meta==read(archive.OUT/'p4440-inventory.json')
         and len(meta['artifacts'])==23,'parent files')
    return p,pf

def inventory():
    return {p.name:file_sha(p) for p in sorted(DEST.iterdir()) if p.is_file() and p.name!='index.json'}

def data():
    q=read(SOURCE/'questions.json')
    rows=q['cases']
    ix,_=layout.layout(rows)
    cfg=q['design']
    colors=cfg['colors']
    choices=cfg['choices']
    lookup={v:i for i,ids in enumerate(choices) for v in ids}
    need(len(colors)==len(choices)==11 and len(lookup)==sum(map(len,choices)),'colour choices')
    with np.load(SOURCE/'scores.npz',allow_pickle=False) as z:
        s=z['scores']
    need(s.shape==(248,16) and s.dtype==np.float32 and np.isfinite(s).all(),'score format')
    saved=[json.loads(v) for v in (SOURCE/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    audit=[]
    for row,obs,v in zip(rows,saved,s,strict=True):
        need(v[11]==int(v[11]) and v[12]==int(v[12]) and v[11]!=v[12] and v[13]>=v[14],'top scores')
        strict=bool(v[13]>v[14])
        top=int(v[11])
        hue=lookup.get(top,-1) if strict else -1
        gold=row['gold']
        need(obs==dict(case_id=row['case_id'],gold=gold,top=top,hue=hue,
            correct=(gold==hue if gold>=0 else None)),'case scoring')
        if row['item']>=0:
            food=cfg['foods'][row['item']]
            need([food[k] for k in ('name','stage','genus')]==[row[k] for k in ('noun','stage','genus')],'identity')
            if row['role']<2:
                need(gold==colors.index(food[('skin','flesh')[row['role']]]),'reference')
        need(row['pos'][-1]==len(row['ids'])-1 and max(row['spans']['N']+row['spans']['P'])<row['pos'][-1],
             'cue visibility')
        audit.append(dict(**obs,token=top if hue>=0 else -1,all_tokens=top if strict else -1,
            emitted=hue,group=alg.winner(v[:11]),tie=not strict,noncolour=strict and hue<0,
            margin=float(v[13])-float(v[14]),scores=v[:11].tolist()))
    return rows,colors,ix,audit

def decode(rows,colors,ix,audit):
    conditions={}
    frames={}
    groups={'distinct':list(range(4,11)),'pilot':list(range(4)),'variable':list(range(11,17)),
            'same':list(range(17,20)),'core':list(range(11)),'all':list(range(20))}
    for form in (0,1):
        for order in ('NP','PN'):
            key=f'{form}_{order}'
            pos=[[ix[i,form,order,role] for role in (0,1)] for i in [*range(20),-1]]
            pairs=[]
            for i,(l,r) in enumerate(pos[:-1]):
                a,b=rows[l],rows[r]
                need(i in groups[a['stage']] and a['stage']==b['stage'] and len(a['spans']['N'])==len(b['spans']['N']),
                     'stage/length')
                pairs.append(dict(item=i,noun=a['noun'],genus=a['genus'],stage=a['stage'],length=len(a['spans']['N']),
                    rows=[a['case_id'],b['case_id']],**{k:[audit[l][k],audit[r][k]]
                    for k in ('gold','emitted','group','token','all_tokens','scores')}))
            anon=np.array([audit[j]['scores'] for j in pos[-1]])
            sets={}
            for group,idx in groups.items():
                for ll in set(pairs[i]['length'] for i in idx):
                    actual={tuple(len(rows[j]['ids']) for j in pos[i]) for i in idx if pairs[i]['length']==ll}
                    need(len(actual)==1,'noun length does not match actual answer positions')
                sets[group]=alg.evaluate([pairs[i] for i in idx],anon,colors)
            conditions[key]=dict(pairs=pairs,panels=sets,
              exceptions={k:[audit[j]['case_id'] for pair in pos[:-1] for j in pair if audit[j][k]] for k in ('tie','noncolour')})
            frames[key]=np.array(pos)
    return conditions,frames

def states(rows,frames,progress):
    widths={}
    for name,n in [('pilot',48),('panel',200)]:
        with np.load(SOURCE/(name+'_native.npz'),allow_pickle=False) as z:
            sizes={k:list(z[k].shape) for k in z.files}
            need(sizes=={k:[n,v] for k,v in zip(['b28','b29','b30','b32','b34'],[256,256,128,384,51])},'width')
            widths[name]=sizes
    fields=[]
    for start in range(0,41,8):
        batch=[]
        for name,n in [('pilot',48),('panel',200)]:
            with np.load(SOURCE/f'{name}_states_{start:02d}.npz',allow_pickle=False) as z:
                raw=z['states']
                need(raw.dtype==np.uint16 and raw.shape==(min(41-start,8),n,4,5120),'residual identity')
                batch.append(raw[:,:,-1].copy())
        xs=(np.concatenate(batch,axis=1).astype(np.uint32)<<16).view(np.float32)
        need(np.isfinite(xs).all(),'nonfinite')
        for layer,x in enumerate(xs,start):
            f={}
            for key,idx in frames.items():
                d=x[idx].astype(np.float64)
                if layer==0:
                    need(np.array_equal(d,np.broadcast_to(d[0,0],d.shape)),'answer positions differ at embedding')
                f[key]={}
                for typ,ids in [('distinct',range(4,11)),('core',range(11)),('all',range(20))]:
                    part=[rows[idx[i,0]] for i in ids]
                    f[key][typ]=alg.field_metric(d[list(ids)],[t['genus'] for t in part],d[-1],
                                                [len(t['spans']['N']) for t in part])
            fields.append(dict(layer=layer,conditions=f))
        progress(len(fields))
    need(len(fields)==41,'layer count')
    return widths,fields

def calculate(progress):
    rows,colors,ix,audit=data()
    need(read(SOURCE/'conclusion.json')['pilot_pass'],'original pilot')
    cond,frames=decode(rows,colors,ix,audit)
    widths,fields=states(rows,frames,progress)
    return dict(colors=colors,conditions=cond,widths=widths,scope=NOTE,
                criteria=RULE,n_questions=len(rows),n_pairs=80,layers=len(fields)),fields,audit

def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')

def run(p,pf):
    need(not DEST.exists(),'do not repeat local run')
    DEST.mkdir()
    start=time.monotonic()
    def progress(n):
        elapsed=time.monotonic()-start
        line=f'{now()} layers={n}/41 elapsed={elapsed:.2f}s eta={(elapsed*(41-n)/n if n else None)}'
        with (DEST/'output.log').open('a',encoding='utf8') as f: print(line,file=f,flush=True)
        print(line,flush=True)
        check_write(DEST,16*2**20)
        if elapsed>300: raise TimeoutError('CPU limit')
    state='failed'
    try:
        progress(0)
        save(DEST/'reproducibility.json',dict(started=now(),scope=NOTE,run_id=None,environment=runtime_identity(),
             protocol=digest(p),preflight=file_sha(PF),inventory=file_sha(archive.OUT/'p4440-inventory.json')))
        for src in [*CODE,SOURCE/'questions.json',SOURCE/'scores.npz',PLAN,PF]:
            shutil.copyfile(src,DEST/src.name)
            need(file_sha(DEST/src.name)==file_sha(src),'copy')
        report,fields,rows=calculate(progress)
        save(DEST/'conclusion.json',report)
        save(DEST/'layers.json',fields)
        with (DEST/'case_results.jsonl').open('x',encoding='utf8') as f:
            for row in rows: print(json.dumps(row,ensure_ascii=False),file=f)
        need(inputs(pf['preflight_id'])==(p,pf),'identity drift')
        state='completed'
    except BaseException as e:
        if isinstance(e,(KeyboardInterrupt,TimeoutError)): state='interrupted'
        save(DEST/'error.json',dict(reason=traceback.format_exc()))
        raise
    finally:
        save(DEST/'index.json',dict(state=state,ended=now(),scope=NOTE,run_id=None,files=inventory()))
    print(state, 'questions=248 pairs=80 layers=41')

def verify():
    idx=read(DEST/'index.json')
    need(idx['state']=='completed' and idx['files']==inventory(),'bad inventory')
    report,fields,rows=calculate(lambda n:None)
    need(report==read(DEST/'conclusion.json') and fields==read(DEST/'layers.json') and
         rows==[json.loads(l) for l in (DEST/'case_results.jsonl').read_text(encoding='utf8').splitlines()],
         'different readback')
    print('verified 248 scores / 80 pairs / 41 layers',file_sha(DEST/'index.json'))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['check','local','verify'])
    parser.add_argument('--token-file',type=Path)
    parser.add_argument('--preflight-id')
    arg=parser.parse_args()
    check_write(OUT,128*2**20)
    OUT.mkdir(exist_ok=True)
    if arg.action=='check':
        check(arg.token_file)
    elif arg.action=='local':
        run(*inputs(arg.preflight_id))
    else:
        inputs(read(PF)['preflight_id'])
        verify()
