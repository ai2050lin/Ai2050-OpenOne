import re
from pathlib import Path

p=Path('D:/AI2050/Ai2050-OpenOne/tests/gpt5/unaided_colour_c1_noun_path_localize.py')
lines=p.read_text(encoding='utf-8').split('\n')
# locate boundaries
i0=next(i for i,l in enumerate(lines) if l.startswith('def randmask'))
i1=next(i for i,l in enumerate(lines) if l.startswith('def boot('))
new='''def run_packet(model,packet,spec,choices,record,repeat,index,total,start,archived,progress):
    from real_object_color_atlas import logits_info
    t=model.t;n=packet['real'];rows=packet['rows'];c=setup(model,rows)
    keys=[q['case_id'] for q in rows];spans={k:v[:n] for k,v in c['spans'].items()}
    units=spec['units'];heads=units['fold0']['heads'];head_by=units['head_layers'];U=units['gp']+units['g5']
    branches=[];Ks=[];Vs=[];hin=[];passes=0
    head_cols={};off=len(U)
    for lay in head_by:
        hid=[h['head'] for h in heads if h['layer']==lay]
        head_cols[lay]=(off,hid);off+=128*len(hid)
    mlen=off
    arm_list=arm_specs()
    assert off==len(U)+8*128 and len({a['name'] for a in arm_list})==len(arm_list)
    mechs={a['name']:np.zeros((n,mlen),np.float16) for a in arm_list}
    for b in range(LAYERS):
        with model.block(b) as layer:
            x,k,v,a,y=base_block(model,layer,c)
            Ks.append(k[:n].clone());Vs.append(v[:n].clone());hin.append(x[:n,-1].clone())
            if b==0:
                ang=tuple(e[:n,-1:] for e in model.rope(x,c['position']));vis=c['valid'][:n,None,None,:]
                for arm in arm_list:
                    branches.append(dict(name=arm['name'],state=hin[0],cut=arm['cut'],tgt=arm['tgt'],start=arm.get('start',0)))
            for br in branches:
                if b>=br['start']:
                    out,z,aa=branch(model,layer,br,ang,Ks[b],Vs[b],vis,b,spans);br['state']=out;passes+=1
                    if b==34:
                        mechs[br['name']][:,:len(U)]=aa[:,U].float().cpu().numpy().astype(np.float16)
                    if b in head_cols:
                        o,hid=head_cols[b]
                        mechs[br['name']][:,o:]=z.view(z.shape[0],40,128)[:,hid,:].reshape(n,-1).float().cpu().numpy().astype(np.float16)
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} ({packet["split"]}, {n} rows)',index*LAYERS+b+1,total*LAYERS,start,model)
    names=arm_names(spec)
    lg={'base':model.logits(hin[-1].cuda())}
    for br in branches:
        lg[br['name']]=model.logits(br['state'].cuda())
    assert set(names)==set(lg) and len(names)==len(lg)
    stack=[lg[nm] for nm in names]
    base=stack[0];bf=base.float();lp=bf.log_softmax(-1)
    top=bf.argmax(-1);bt=bf.gather(1,top[:,None])[:,0]
    pooled=t.stack([logits_info(lg,choices) for lg in stack],0)
    S=pooled.cpu().numpy();TOP=[top.cpu().numpy()];PROB=[lp.gather(1,top[:,None])[:,0].exp().cpu().numpy()]
    KL=[np.zeros(n,np.float32)];DT=[np.zeros(n,np.float32)]
    for lgi in stack[1:]:
        lf=lgi.float();lq=lf.log_softmax(-1)
        KL.append(((lp.exp()*(lp-lq)).sum(-1)).cpu().numpy())
        PROB.append(lq.gather(1,top[:,None])[:,0].exp().cpu().numpy())
        DT.append((lf.gather(1,top[:,None])[:,0]-bt).cpu().numpy())
        TOP.append(lf.argmax(-1).cpu().numpy())
    KL=np.stack(KL);DT=np.stack(DT);TOP=np.stack(TOP)
    info=dict(split=packet['split'],n=n,case_ids=keys,passes=passes,
        archive_exact=int(sum(S[0,i].tolist()==archived[keys[i]]['scores'][0] and int(TOP[0,i])==archived[keys[i]]['top'][0] for i in range(n))))
    shams=[i for i,nm in enumerate(names) if nm.startswith('sham@')]
    info.update(sham_max_kl=float(max(KL[i].max() for i in shams)),sham_max_abs_dtop=float(max(np.abs(DT[i]).max() for i in shams)))
    if repeat:
        c2=setup(model,rows)
        for b in range(LAYERS):
            with model.block(b) as layer:
                base_block(model,layer,c2)
        again=model.logits(c2['x'][:n,-1].cuda())
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,names=names,scores=S.astype(np.float32),top=TOP,prob=np.stack(PROB),kl=KL,dtop=DT,
        mechs={nm:mechs[nm] for nm in names if nm in mechs})


def acquire(smoke,rehearsal=False):
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))
    if smoke or rehearsal:
        qs=lines(FIXED/'questions.jsonl');spec=provisional_spec();dest.mkdir(parents=True,exist_ok=True)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
    choices=spec['choices'];archived={r['case_id']:r for r in lines(FIXED/'case_results.jsonl')}
    packs=packets(qs)
    if smoke or rehearsal:
        packs=[packs[i] for i in SMOKE_PACKETS]
    tech=[];coll={};mech={};names=None;start=monotonic()
    print(f'Loading BF16 engine; {len(packs)} packets x {LAYERS} layers; smoke={smoke or rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.inference_mode():
        model=bounded_engine(Engine)()
        try:
            for index,packet in enumerate(packs):
                tick=monotonic()
                out=run_packet(model,packet,spec,choices,not smoke,(smoke or rehearsal) or index==len(packs)-1,index,len(packs),start,archived,progress)
                assert names is None or names==out['names'];names=out['names']
                seconds=monotonic()-tick
                info=out['info']|dict(seconds=round(seconds,2),ms_per_branch_pass=round(1000*seconds/max(1,out['info']['passes']),2),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))
                tech.append(J(info));print(json.dumps({k:v for k,v in J(info).items() if k not in ('names','case_ids')},ensure_ascii=False),flush=True)
                for key in ('scores','top','prob','kl','dtop'):
                    coll.setdefault(key,[]).append(out[key])
                for nm,arr in out['mechs'].items():
                    mech.setdefault(nm,[]).append(arr)
                if not smoke:
                    np.savez_compressed(dest/'scan-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                        case_ids=np.array([c for x in tech for c in x['case_ids']]))
            reps=[x for x in tech if 'repeat_equal' in x]
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,packets=len(tech),rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                archive_exact=sum(x['archive_exact'] for x in tech),archive_total=sum(x['n'] for x in tech),
                repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
                sham_max_kl=max(x['sham_max_kl'] for x in tech),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in tech),
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),passes=sum(x['passes'] for x in tech),
                ms_per_branch_pass=round(float(np.mean([x['ms_per_branch_pass'] for x in tech])),2),per_packet=tech)
            if not smoke:
                save(dest/'arm-names.json',names)
                np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                    case_ids=np.array([c for x in tech for c in x['case_ids']]))
                np.savez_compressed(dest/'mech-raw.npz',**{nm:np.concatenate(lst,0) for nm,lst in mech.items()})
        finally:
            model.close()
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)

'''
lines[i0:i1]=new.split('\n')
p.write_text('\n'.join(lines),encoding='utf-8',newline='')
print('replaced',i0,i1)
