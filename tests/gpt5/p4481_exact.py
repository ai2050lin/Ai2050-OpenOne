"""Compute every exposed off-target under a single, fixed input-row change. No dataset or response dependent edit routing."""
import p4481_pulse as pulse,p4481_share as original
from p4481_pulse import (src0,jvp,tan,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,LAST,BASE,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,plan_for,DOSES)
ROOT=BASE/'exact';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='afad244c86004892d43b22c3304fa2c3b26ae08ffbaad10d649636eb1a8e30cf'
RULE=('After observing one-site pulse results. Each directed token pair defines one fixed counterfactual perturbation of '
 'one input embedding row. Evaluate every 680-case original sentence that reads the row at any position, all '
 'occurrences, independent replicas. Non-readers identical by construction (input only; untied output). Two doses. '
 'Deduplicate by (row,peer,prompt). Reuse all matching complete pulse outputs where possible, replay first 32 '
 'targets as parity controls. No change in other inputs. Report target-reference and unweighted unique exposures '
 'separately. Count alternate name, own fruit, all other species, nearest genus, raw first group change, strict '
 'flower losses, and logscore shift norm ratio. Use original strict flowers, not paired color knowledge assumption. '
 'Report exact protection failures among target changes, paired both names same new group and both directions '
 'same new group with all non-targets preserved. No target color chosen, these are sensitivity diagnostics only, '
 'not editing evidence. No formal power claim for rare flips. GPU12 GiB free RAM9GiB disk1GiB 2700s.')
def layout(q):
    rows=q['cases'];sel=src0.select(rows)
    reads={}
    for j,x in enumerate(rows):
        for v in set(x['ids']):reads.setdefault(v,[]).append(j)
    known={(x['row'],x['peer'],i):i for i,x in enumerate(sel)}
    pairs=sorted({(x['row'],x['peer']) for x in sel[:340]})
    uses=[(a,b,j) for a,b in pairs for j in reads[a]]
    missing=[u for u in uses if u not in known]
    again=sorted(known)[:32];tasks=again+missing
    need(set(known)<=set(uses) and len(tasks)<5500,'exposure budget')
    return pairs,uses,known,tasks
def design():
    q=dataset(sent);a,y,known,tasks=layout(q)
    return plan_for(__file__,'exact','P4481 重放冻结输入后核对单行嵌入改变对所有共用该行的物种和部位的干扰',
       '单行扰动在异名上容易漏选，读到同一行的其他对象可能同时受影响。','枚举全部读者，跨问句固定每个输入行的变化，复用已测同值并检查逐位一致。',
       RULE+' Failed duplicate parity on two controls. Reconstruct the 8-row GPU delta rounding, compare all actual BF16 inputs against locked directions, recompute every case with a differing input, replay all controls. Require all 32 exact. Abort if unresolved.',q,dict(stopped=file_sha(BASE/'repair'/'preflight.json'),failed=file_sha(original.D/'index.json'),seed=4440,parent=REF,pairs=len(a),all=len(y),compute=len(tasks),jobs=digest(tasks),doses=DOSES),
       ['p4481_source.py','p4481_predict.py','p4481_pulse.py','p4481_share.py','p4481_repair.py'],True,range(41),
       'Uniform row change per replica. Only terminal first-step score comparison and 9998 readout required.')
def prior():
    need(file_sha(pulse.D/'index.json')==REF,'exposure')
    b.prior(pulse);b.prior(jvp)
    idx=read(original.D/'index.json')
    need(file_sha(original.D/'index.json')=='05084f19b898c3d0dc6ffe02c7e66a9a91cc6736e2be5cd1acc08751bccd7c45' and idx['state']=='failed' and idx['files']==src.inventory(original.D),'failed state')
def run(q,s):
    t,old,log=base.n.runner(D,2700,12)
    t.backends.cuda.matmul.allow_tf32=False
    pairs,uses,known,tasks=layout(q);N=len(tasks);rows=q['cases'];save(D/'questions.json',q)
    save(D/'jobs.json',tasks)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices'];E=net.net.model.embed_tokens.weight
        locked=np.load(jvp.D/'locked.npz')['shift'];sel=src0.select(rows)
        table={}
        for j,v in enumerate(sel):
            key=v['row'],v['peer']
            if key in table:need(np.array_equal(locked[table[key]],locked[j]),'direction mismatch')
            table[key]=j
        fixed=t.from_numpy(locked).cuda()
        def direction(group):return fixed[[table[a,c] for a,c,k in group]]
        need(read(original.D/'jobs.json')==[list(v) for v in tasks],'original jobs')
        padded=tasks+[tasks[0]]*((-N)%8);errs=[]
        for i in range(0,len(padded),8):
            group=padded[i:i+8];a,c,_=t.tensor(group,device='cuda').T
            orig=jvp.shift(t,net,(a,c,None));now=direction(group);ref=E[a].float()
            errs.append(t.stack([((ref+orig*d).bfloat16()!=(ref+now*d).bfloat16()).sum(1) for d in DOSES],1))
        shifts=t.cat(errs).cpu().numpy()[:N]
        todo=sorted(set(range(32))|set(np.where(shifts.any(1))[0].tolist()))
        oldraw=np.load(original.D/'scores.npy');oldunit=np.load(original.D/'z.npy')
        save(D/'input_audit.json',dict(changed=(shifts>0).sum(0).tolist(),terms=shifts.sum(0).tolist(),controls=shifts[:32].tolist(),
              todo=todo,positions=np.where(shifts.any(1))[0].tolist()))
        np.save(D/'inputs.npy',shifts)
        tasks=[tasks[j] for j in todo];N=len(todo)
        jobs=tasks+[tasks[0]]*((-N)%8)
        states=[];meta=[]
        for i in range(0,len(jobs),8):
            group=jobs[i:i+8];batch=[rows[j] for a,c,j in group]
            x,mask,rot,_=old.inputs(net,batch)
            a,c,_=t.tensor(group,device='cuda').T
            delta=direction(group);ref=E[a].float()
            which=t.zeros(8,64,device='cuda',dtype=t.bool)
            for l,v in enumerate(batch):
                positions=[j+64-len(v['ids']) for j,w in enumerate(v['ids']) if w==group[l][0]]
                need(bool(positions),'reader');which[l,positions]=True
            for d in DOSES:
                states.append(t.where(which[:,:,None],(ref+delta*d).to(x.dtype)[:,None],x))
                meta.append((mask,rot))
        log('ready',1,42)
        for l in range(40):
            with net.block(l) as layer:
                captured=[]
                def unit(module,args):
                    captured.append(args[0][:,-1,9998].clone())
                if l==34:hook=layer.mlp.down_proj.register_forward_pre_hook(unit)
                for j,(mask,rot) in enumerate(meta):states[j]=old.apply(layer,states[j],mask,rot)
                if l==34:
                    hook.remove()
                    z=t.stack(captured).view(-1,2,8).transpose(1,2).reshape(-1,2)
                    oldunit[todo]=old.bits(z[:N]);np.save(D/'z.npy',oldunit)
            if l%2==0 or l>=34:log('B'+str(l),l+2,42)
        out=t.stack([v[:,-1] for v in states]).view(-1,2,8,5120).transpose(1,2).reshape(-1,2,5120)[:N]
        del states
        oldraw[todo]=base.util.logits(t,net,out);np.save(D/'scores.npy',oldraw);log('done',42,42)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(q==read(D/'questions.json'),'questions')
    pairs,uses,known,tasks=layout(q);rows=q['cases'];sel=src0.select(rows)
    need(read(D/'jobs.json')==[list(v) for v in tasks],'jobs')
    raw=np.load(D/'scores.npy');unit=np.load(D/'z.npy')
    old=np.load(pulse.D/'scores.npy');ix=[pulse.arm(d) for d in DOSES]
    orig=old[:,0];original_z=np.load(pulse.D/'block34.npz')['z']
    good=np.array([v['strict'] for v in lines(pulse.D)])
    check=[known[t] for t in tasks[:32]]
    need(np.array_equal(old[check][:,ix,:15],raw[:32,:,:15]) and np.array_equal(unit[:32],original_z[check][:,ix]),'duplicate parity')
    need(np.isfinite(raw).all(),'scores')
    lookup={k:raw[i] for i,k in enumerate(tasks)}
    lookup.update({k:old[i,ix] for k,i in known.items()})
    by={key:[] for key in pairs}
    for a,c,i in uses:by[a,c].append(i)
    flat=np.stack([lookup[k] for k in uses]);prior=b.color(orig,q)
    colors=b.color(flat.reshape(-1,16),q).reshape(len(flat),2)
    pos={k:i for i,k in enumerate(uses)}
    y=center(flat)-center(orig[[k[2] for k in uses]])[:,None]
    stats=[];tab=[];rep=dict(copies=len(pairs),reader_cases=len(uses),new=len(tasks)-32,replay=32)
    for j,d in enumerate(DOSES):
        report=rep[str(d)]={}
        missing=np.array([k not in known for k in uses])
        baseids=np.array([k[2] for k in uses])
        diff=colors[:,j]!=prior[baseids]
        report['additional']=dict(n=int(missing.sum()),changed=int((missing&diff).sum()),
             strict=int((missing&good[baseids]).sum()),lost=int((missing&diff&good[baseids]).sum()))
        cases=[]
        for i,t in enumerate(sel[:340]):
            a,c=t['row'],t['peer'];dates=by[a,c]
            def loc(x):return pos[a,c,x]
            def col(x):return int(colors[loc(x),j] if x in dates else prior[x])
            def changed(x):return col(x)!=prior[x]
            other=[k for k in dates if rows[k]['taxon']!=rows[i]['taxon']]
            ownfruit=[k for k in dates if rows[k]['taxon']==rows[i]['taxon'] and k>=340]
            near=[k for k in other if rows[k]['taxon']==rows[i^2]['taxon']]
            victims=[k for k in other if changed(k)];harm=[k for k in victims if good[k]]
            hit=col(i);joint=bool(hit>=0 and changed(i) and changed(i^1) and col(i^1)==hit)
            effect=float(np.linalg.norm(y[loc(i),j]))
            othermax=max([float(np.linalg.norm(y[loc(k),j])) for k in other]+[0.])
            fruitmax=max([float(np.linalg.norm(y[loc(k),j])) for k in ownfruit]+[0.])
            cases.append(dict(id=rows[i]['case_id'],name=rows[i]['noun'],taxon=rows[i]['taxon'],dose=d,row=a,peer=c,orig=int(prior[i]),
               after=hit,strict=bool(good[i]),changed=bool(changed(i)),ownfruit=any(changed(k) for k in ownfruit),alias=bool(changed(i^1)),
               exposed=bool(other),count=len(other),other=bool(victims),victims=victims,harm=harm,
               losses=len(harm),near=any(changed(k) for k in near),amplitude=effect,fruitmax=fruitmax,othermax=othermax,
               joint=joint,clean=joint and not victims and not any(changed(k) for k in ownfruit)))
        tab.extend(cases)
        for key in ['taxon','common','both']:
            group=[v for k,v in enumerate(cases) if key=='both' or key==rows[k]['name']]
            one=dict(dose=d,source=key,n=len(group))
            for label in ['changed','ownfruit','alias','exposed','other','near','joint','clean']:
                one[label]=sum(v[label] for v in group)
            one.update(strict=sum(v['strict'] for v in group),lost=sum(v['strict'] and v['changed'] for v in group),
                any_loss=sum(bool(v['harm']) for v in group),other_if_change=sum(v['other'] and v['changed'] for v in group),
                fruit_if_change=sum(v['ownfruit'] and v['changed'] for v in group),
                max_other_ge_target=sum(v['othermax']>=v['amplitude']>0 for v in group),
                max_fruit_ge_target=sum(v['fruitmax']>=v['amplitude']>0 for v in group))
            stats.append(one);report[key]=one
        report['dyad']=sum(any(cases[i+x]['clean'] and cases[i+y]['clean'] and cases[i+x]['after']==cases[i+y]['after']
                                  for x in [0,1] for y in [2,3]) for i in range(0,340,4))
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
