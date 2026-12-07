NEW_RUN_PACKET = r'''FORK_GROUPS=('b36','b39')


def run_packet(model,packet,spec,choices,record,repeat,index,total,start,archived,progress):
    from real_object_color_atlas import logits_info
    t=model.t;n=packet['real'];rows=packet['rows'];c=setup(model,rows)
    keys=[q['case_id'] for q in rows];masks={};branches=[];forks={};Ks=[];Vs=[];hin=[];yout=[]
    mass=np.zeros((n,LAYERS,len(LEVELS)),np.float32);passes=0
    def spawn(name,state,edit,units=None,start=0):
        branches.append(dict(name=name,state=state,edit=edit,units=units,start=start))
    for b in range(LAYERS):
        with model.block(b) as layer:
            x,k,v,a,y=base_block(model,layer,c)
            Ks.append(k[:n].clone());Vs.append(v[:n].clone());hin.append(x[:n,-1].clone());yout.append(y[:n,-1].clone())
            mag=a[:n,-1].float().abs();srt=mag.sort(-1,descending=True).values;tot=srt.sum(-1)+1e-9
            for li,kk in enumerate(LEVELS.values()):
                mass[:,b,li]=(srt[:,:kk].sum(-1)/tot).cpu().numpy()
            if b==0:
                ang=tuple(e[:n,-1:] for e in model.rope(x,c['position']));vis=c['valid'][:n,None,None,:]
                if record:
                    for j in JOINT:
                        spawn(j,hin[0],j)
            here={g:ids for g,(blk,ids) in spec['units'].items() if blk==b and (record or g in FORK_GROUPS)}
            if record:
                for arm in SCAN:
                    spawn(f'{arm}@{b}',hin[b],arm)
                for g,ids in here.items():
                    if g not in FORK_GROUPS:
                        spawn(g,hin[b],'units',ids)
            else:
                for arm in SCAN:
                    spawn(f't{arm}@{b}',hin[b],arm)
            if b in SHAM:
                spawn(f'sham@{b}',hin[b],None)
            for br in branches:
                if b>=br['start']:
                    br['state']=branch(model,layer,br,ang,Ks[b],Vs[b],vis,b,keys,masks);passes+=1
            for g,ids in here.items():
                if g in FORK_GROUPS:
                    # Archived geometry: the whole 12x64 batch runs on with the edit at the last position only,
                    # so the fork is bit-comparable with the archived arm ([12,64,5120] GEMMs, no pooled arm).
                    out=full_block(model,layer,c,x.clone(),ids)[3].cpu()
                    forks[g]=out
                    if record:
                        spawn(g+'_ctrl',(yout[b].float()+rotate(out[:n,-1].float()-yout[b].float())).to(yout[b].dtype),None,b+1)
                elif record:
                    arm=next(br for br in branches if br['name']==g)
                    spawn(g+'_ctrl',(yout[b].float()+rotate(arm['state'].float()-yout[b].float())).to(yout[b].dtype),None,b+1)
            for g in forks:
                if g not in here:
                    forks[g]=full_block(model,layer,c,forks[g].cuda())[3].cpu()
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} ({packet["split"]}, {n} rows)',index*LAYERS+b+1,total*LAYERS,start,model)
    names=arm_names(spec) if record else ['base']+[br['name'] for br in branches]+sorted(forks)
    lg={'base':model.logits(c['x'][:n,-1].cuda())}
    for br in branches:
        lg[br['name']]=model.logits(br['state'].cuda())
    for g in forks:
        lg[g]=model.logits(forks[g][:n,-1].cuda())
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
    ok={};elig={}
    for g in sorted(forks):
        j=ARCHIVED_ARMS.index(g);a=names.index(g)
        elig[g]=int(sum(len(archived[keys[i]]['scores'])>j and len(archived[keys[i]]['top'])>j for i in range(n)))
        ok[g]=int(sum(S[a,i].tolist()==archived[keys[i]]['scores'][j] and int(TOP[a,i])==archived[keys[i]]['top'][j]
            for i in range(n) if len(archived[keys[i]]['scores'])>j and len(archived[keys[i]]['top'])>j))
    info.update(group_archive_exact=ok,group_archive_eligible=elig,fork_seconds=None)
    if repeat:
        c2=setup(model,rows)
        for b in range(LAYERS):
            with model.block(b) as layer:
                base_block(model,layer,c2)
        again=model.logits(c2['x'][:n,-1].cuda())
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(info=info,names=names,scores=S,top=TOP,prob=np.stack(PROB),kl=KL,dtop=DT,mass=mass)
'''

NEW_ACQUIRE_LOOP = r'''            for index,packet in enumerate(packs):
                tick=monotonic()
                out=run_packet(model,packet,spec,choices,not smoke,smoke or index==len(packs)-1,index,len(packs),start,archived,progress)
                assert names is None or names==out['names'];names=out['names']
                seconds=monotonic()-tick
                info=out['info']|dict(seconds=round(seconds,2),ms_per_branch_pass=round(1000*seconds/max(1,out['info']['passes']),2),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3))
                tech.append(J(info));print(json.dumps({k:v for k,v in J(info).items() if k not in ('names','case_ids')},ensure_ascii=False),flush=True)
                if not smoke:
                    for key in ('scores','top','prob','kl','dtop'):
                        coll.setdefault(key,[]).append(out[key])
                    mass.append(out['mass'])
                    np.savez_compressed(dest/'scan-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},mass=np.concatenate(mass,0),
                        case_ids=np.array([c for x in tech for c in x['case_ids']]))
            reps=[x for x in tech if 'repeat_equal' in x]
            summary=dict(layout=[BATCH,WIDTH],smoke=smoke,packets=len(tech),rows=sum(x['n'] for x in tech),seconds=round(monotonic()-start,1),
                archive_exact=sum(x['archive_exact'] for x in tech),archive_total=sum(x['n'] for x in tech),
                repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
                sham_max_kl=max(x['sham_max_kl'] for x in tech),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in tech),
                group_archive_exact={g:sum(x['group_archive_exact'][g] for x in tech) for g in FORK_GROUPS},
                group_archive_eligible={g:sum(x['group_archive_eligible'][g] for x in tech) for g in FORK_GROUPS},
                cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),passes=sum(x['passes'] for x in tech),
                ms_per_branch_pass=round(float(np.mean([x['ms_per_branch_pass'] for x in tech])),2),per_packet=tech)
            if not smoke:
                save(dest/'arm-names.json',names)
                np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},
                    mass=np.concatenate(mass,0),case_ids=np.array([c for x in tech for c in x['case_ids']]))
'''

import io
P = r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\unaided_colour_layer_sparsity.py'
s = io.open(P, encoding='utf-8').read()
a = s.index('def run_packet(')
b = s.index('\n\n\ndef acquire(')
assert s.count('def run_packet(') == 1
s = s[:a] + NEW_RUN_PACKET.rstrip('\n') + s[b:]
old_loop_start = s.index("            for index,packet in enumerate(packs):")
old_loop_end = s.index("        finally:\n            model.close()")
s = s[:old_loop_start] + NEW_ACQUIRE_LOOP + s[old_loop_end:]
old = "archive_exact=tech['per_packet'][0].get('group_archive_exact',{}).get(g))"
assert s.count(old) == 1
s = s.replace(old, "archive_exact=tech.get('group_archive_exact',{}).get(g),archive_eligible=tech.get('group_archive_eligible',{}).get(g))")
io.open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('patched')
