"""Bounded native B0–B39 acquisition for behaviour-qualified open green families."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from green_source_shape_behavior import OUT as BEHAVIOR, ARMS, BATCH, CAP
from green_source_shape_technical import OUT as TECH, CENTER, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, read, save, parent_receipt, assert_closed, readback, validate_plan, write_questions, block, bounded_engine, GpuLease


OUT = TECH.parent/'green_source_shape_discovery_v1'
RUN = 'qwen14-green-source-shape-discovery-fields-v1'
METHOD = 'qwen14-green-source-shape-discovery-fields.v1'
SECONDS = 2400
CHUNK = 48


def prepare(archive):
    if archive.request(f'/runs?method={METHOD}&limit=1')['total']:
        raise ValueError('Discovery capture already registered; inspect prior status')
    proof=parent_receipt(archive,BEHAVIOR,('questions.jsonl','protocol.json','conclusion.json','case_results.json','materials.json'))
    if proof['status']!='current_center_verified' or not read(BEHAVIOR/'conclusion.json')['passed']:
        raise ValueError('Behaviour gate is required before discovery capture')
    parent=read(BEHAVIOR/'protocol.json')
    by=defaultdict(dict)
    for r in read(BEHAVIOR/'case_results.json'):
        by[r['family_id'],r['frame']][r['arm']]=r
    matching=defaultdict(list)
    for (family,frame),arms in by.items():
        if set(arms)==set(ARMS) and all(r['correct'] for r in arms.values()) and arms['recall']['tokens'][0]==arms['copy']['tokens'][0]:
            matching[family].append(frame)
    panel={k for k,v in matching.items() if sorted(v)==[0,1]}
    original=[json.loads(l) for l in (BEHAVIOR/'questions.jsonl').read_text(encoding='utf-8').splitlines()]
    cut=[r|{'original_first':by[r['family_id'],r['frame']][r['arm']]['tokens'][0]}
         for r in original if r['family_id'] in panel and r['arm']!='foil']
    if len(panel)<32 or len(cut)!=len(panel)*6:
        raise ValueError('Registered behaviour summary and independent family gate differ')
    width=max(len(r['input_ids']) for r in original)+CAP
    selection={'source':proof,'tick_budget_seconds':SECONDS,'width':width,'shape_sites':['noun','attribute','answer'],
         'reserve_time':.15,'same_approved_plan':read(TECH/'run-permit.json')['phase3688_proposal_sha256'],
         'objective':'actual first log probability and fixed green vs highest non-green pooled colour margin. Rival chosen from equal-weight paired recall and copy native logits, reused for shape.',
         'scope':'Previously opened discovery families only; no candidate selection or causal conclusions yet.'}
    save(OUT/'run-permit.json',selection)
    save(OUT/'centre-search.json',proof)
    write_questions(OUT/'questions.jsonl',cut)
    sha=file_sha(OUT/'questions.jsonl')
    script=Path(__file__)
    code=file_sha(script)
    parent.update(title='同词 green · 三臂全层 BF16 原场与逐块归因发现采集',
        objective='保留达到原始行为门的所有开放家族原生数据供社区发现。',
        principle='冻结三臂实际首词，分层暂存完整前缀残差，逐块反传实际首词和共享竞争色分差。',
        hypothesis='可在已批准预算下完整采集用于未来群发现的两目标全层数据。',
        alternatives='原值重放漂移、系统共享显存溢出或到限只取得不完整分片。',
        criteria='每题首 token 复现，全层及三位置身份对齐，全批保留可追溯的原生分片。',
        dataset=parent['dataset']|{'id':'green-source-shape-discovery-fields','case_count':len(cut),'content_sha256':sha,
              'questions_file_sha256':sha,'split_manifest_sha256':digest(sorted(panel)),'exposure':selection['scope']},
        acquisition=parent['acquisition']|{'code_sha256':code,'entrypoint_sha256':code,'questions_file_sha256':sha,'inputs_sha256':digest([r['input_ids'] for r in cut]),
            'generation':{'steps':1,'batch':BATCH,'width':width,'thinking':False},'capture':{'layers':list(range(40)),
            'readouts':selection['shape_sites'],'boundary':'BF16 G/U/A and residual per site, final signed activation times gradient for two objectives'}},
        analysis=parent['analysis']|{'method_version':METHOD,'code_sha256':code,'scoring_sha256':digest(selection),'selection':selection,
            'required_artifact_roles':['questions','case_results','results','protocol','script','log','reproducibility','native_field']},
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(parent)
    save(OUT/'protocol.json',parent)
    (OUT/script.name).write_bytes(script.read_bytes())
    check=archive.preflight(parent)
    save(OUT/'preflight.json',check)
    reg=archive.start(check,RUN,'new_acquisition','已授权四十分钟的三臂全层发现补采；技术与行为均过门。','')
    assert reg['plan_sha']==digest(parent)
    save(OUT/'registration.json',reg)


def bits(x,t):
    return x.detach().contiguous().view(t.uint16).cpu().numpy()


def capture(model,rows,width,palette,deadline):
    t=model.t
    start=time.monotonic()
    from long_color_binding import progress

    packets=[]
    triangle=t.ones((width,width),device='cuda',dtype=t.bool).tril()
    bs=len(rows)
    metadata=[]
    G=np.empty((bs,40,3,17408),dtype=np.uint16)
    U=np.empty_like(G)
    A=np.empty_like(G)
    R=np.empty((bs,41,3,5120),dtype=np.uint16)
    S=np.empty((bs,2,40,17408),dtype=np.float32)
    V=np.empty((bs,model.model.lm_head.out_features),dtype=np.uint16)
    with t.no_grad():
        for offset in range(0,bs,BATCH):
            real=rows[offset:offset+BATCH]
            pads=[width-len(r['input_ids']) for r in real]
            ids=t.tensor([[model.tok.pad_token_id]*pad+r['input_ids'] for r,pad in zip(real,pads)],device='cuda')
            valid=t.arange(width,device='cuda')[None]>=t.tensor(pads,device='cuda')[:,None]
            positions=(valid.cumsum(-1)-1).masked_fill(~valid,0)
            sites=t.tensor([[pad+r['noun_span'][-1],pad+r['attribute_position'],width-1] for r,pad in zip(real,pads)],device='cuda')
            ii=t.arange(len(real),device='cuda')[:,None]
            res=model.decoder.embed_tokens(ids)
            sl=slice(offset,offset+len(real))
            R[sl,0]=bits(res[ii,sites],t)
            packets.append({'sl':sl,'x':res.cpu(),'positions':positions,'mask':valid[:,None,None,:]&triangle,'ii':ii,'sites':sites,'inputs':[]})
        for b in range(40):
            if time.monotonic()>deadline:
                raise TimeoutError('Discovery forward time limit')
            with model.block(b) as layer:
                for c in packets:
                    c['inputs'].append(c['x'])
                    y,(g,u,a)=block(model,layer,c['x'].cuda(),c['mask'],c['positions'])
                    ii,site,sl=c['ii'],c['sites'],c['sl']
                    for tensor,dest in ((g,G),(u,U),(a,A)):
                        dest[sl,b]=bits(tensor[ii,site],t)
                    R[sl,b+1]=bits(y[ii,site],t)
                    c['x']=y.cpu()
            if b in (0,7,15,23,31,39):
                progress('discovery native forward',b+1,40,start,model)

    scores=[]
    seen_first=[]
    for c in packets:
        x=c['x'].cuda().requires_grad_(True)
        z=model.logits(x[:,-1])
        V[c['sl']]=bits(z,t)
        first=z.detach().argmax(-1).tolist()
        seen_first.extend(first)
        c.update(last=x,logits=z.float())
        with t.no_grad():
            scores.extend(t.stack([z[:,ids].float().logsumexp(-1) for ids in palette],dim=1).cpu().tolist())
    if seen_first!=[r['original_first'] for r in rows]:
        raise ValueError('Replayed first token differs from the frozen behavioural capture')
    index={(r['family_id'],r['frame'],r['arm']):i for i,r in enumerate(rows)}
    rivals=[]
    for r in rows:
        rr=scores[index[r['family_id'],r['frame'],'recall']]
        cc=scores[index[r['family_id'],r['frame'],'copy']]
        rivals.append(max((i for i in range(len(palette)) if i!=4),key=lambda i:(rr[i]+cc[i],-i)))
    for c in packets:
        sl=c['sl']
        z=c.pop('logits')
        x=c.pop('last')
        index=t.tensor(seen_first[sl],device='cuda')
        group=t.stack([z[:,ids].logsumexp(-1) for ids in palette],dim=1)
        rival=t.tensor(rivals[sl],device='cuda')
        marg=group[:,4]-group.gather(1,rival[:,None])[:,0]
        logp=z.gather(1,index[:,None])[:,0]-z.logsumexp(-1)
        c['vjp']=[t.autograd.grad(logp.sum(),x,retain_graph=True)[0].cpu(),t.autograd.grad(marg.sum(),x)[0].cpu()]
    for b in range(39,-1,-1):
        if time.monotonic()>deadline:
            raise TimeoutError('Discovery reverse time limit')
        with model.block(b) as layer:
            layer.requires_grad_(False)
            for c in packets:
                x=c['inputs'].pop().cuda().requires_grad_(True)
                y,(_,_,a)=block(model,layer,x,c['mask'],c['positions'])
                for k in (0,1):
                    dx,da=t.autograd.grad(y,(x,a),grad_outputs=c['vjp'][k].cuda(),retain_graph=(k==0))
                    c['vjp'][k]=dx.cpu()
                    S[c['sl'],k,b]=(a[:,-1].detach().float()*da[:,-1].float()).cpu().numpy()
        if b in (39,32,24,16,8,0):
            progress('discovery all-token backward',40-b,40,start,model)
    if not np.isfinite(S).all():
        raise ValueError('Nonfinite neuron attribution')
    for row,first,rival in zip(rows,seen_first,rivals):
        metadata.append({'case_id':row['case_id'],'family_id':row['family_id'],'frame':row['frame'],'arm':row['arm'],
                         'top_id':first,'rival_index':rival,'positions':[row['noun_span'][-1],row['attribute_position'],len(row['input_ids'])-1]})
    return metadata,{'g':G,'u':U,'a':A,'residual':R,'attribution':S,'full_logits':V}


def worker():
    import torch as t

    started=time.monotonic()
    print('Starting qualified green three-arm discovery acquisition.',flush=True)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'glm5'))
    from kv_bf_q14 import Engine

    q=[json.loads(l) for l in (OUT/'questions.jsonl').read_text(encoding='utf-8').splitlines()]
    palette=read(TECH/'color-choices.json')
    w=read(OUT/'run-permit.json')['width']
    done=[]
    with GpuLease():
        m=bounded_engine(Engine)()
        try:
            m.model.requires_grad_(False)
            for offset in range(0,len(q),CHUNK):
                aim=q[offset:offset+CHUNK]
                tick=time.monotonic()
                rows,arrays=capture(m,aim,w,palette,started+SECONDS-35)
                name=f'native-{offset//CHUNK:02}.npz'
                with (OUT/name).open('wb') as stream:
                    np.savez(stream,ids=[r['case_id'] for r in rows],**arrays)
                done.extend(r|{'artifact':name,'row':i} for i,r in enumerate(rows))
                save(OUT/'case_results.json',done)
                elapsed=time.monotonic()-tick
                print(f'Complete native rows {len(done)}/{len(q)}; last batch {elapsed:.1f} seconds.',flush=True)
                remaining=len(q)-len(done)
                if remaining and time.monotonic()-started+1.15*elapsed*remaining/len(aim)>SECONDS:
                    raise TimeoutError('Measured throughput cannot finish frozen panel with required reserve')
            save(OUT/'conclusion.json',{'passed':len(done)==len(q),'completed':len(done),'frozen':len(q),
                'elapsed':round(time.monotonic()-started,2),'new_groups_frozen':False})
        finally:
            m.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('execute','worker'))
    if parser.parse_args().stage=='worker':
        worker()
        return
    checked_dir(OUT,16*2**30,operation='三臂绿色全层归因采集')
    center,archive=Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(archive)
    if (OUT/'worker.log').exists() and not (OUT/'conclusion.json').exists():
        raise ValueError('Previous discovery attempt must be inspected before restarting')
    if not (OUT/'worker.log').exists():
        start=time.monotonic()
        with (OUT/'worker.log').open('w',encoding='utf-8') as f:
            try:
                state=subprocess.run([sys.executable,'-B','-u','-X','utf8',str(Path(__file__)),'worker'],stdout=f,stderr=subprocess.STDOUT,timeout=SECONDS,check=False).returncode
            except subprocess.TimeoutExpired:
                state='timeout'
        if not (OUT/'conclusion.json').is_file():
            save(OUT/'conclusion.json',{'passed':False,'state':state,'elapsed':time.monotonic()-start})
        if not (OUT/'case_results.json').is_file():
            save(OUT/'case_results.json',{'missing':'no complete shards'})
    conclusion=read(OUT/'conclusion.json')
    files={'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
           Path(__file__).name:'script','worker.log':'log'}
    files.update(dict.fromkeys(('registration.json','centre-search.json','preflight.json','run-permit.json'),'reproducibility'))
    indexed=read(OUT/'case_results.json')
    if isinstance(indexed,list):
        files.update(dict.fromkeys({r['artifact'] for r in indexed},'native_field'))
    manifest=OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':role,'retention':'core'} for n,role in sorted(files.items())]})
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else archive.submit(RUN,manifest,
           'completed' if conclusion['passed'] else 'failed','全层原生发现采集及完整度判定。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print(conclusion,flush=True)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
