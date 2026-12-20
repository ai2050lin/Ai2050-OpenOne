"""P4471. Early donor branches with all later blocks recomputed on the recipient sequence."""
import json,csv
from contextlib import ExitStack
import p4470_bridge as br,p4470_transfer as tr,p4470_heads as h
from p4470_heads import (np,read,save,need,file_sha,digest,HERE,validate_plan,b,src,execute,threadpool_limits,f64,
                         check_write,parent,g,m,HUES,Path)
BASE=h.BASE.parent/'p4471'
ROOT=BASE/'early';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='d5e945156b2b5cafb5aff909fa48b92eac8ead4e4505f324034bd6b29a427134'
MAIN=['A','M','AM']
CORE=['base',*MAIN,'A57','M57','A812','M812','state5','roll']
ARMS=CORE+[s+'_'+k for k in ['H','U'] for s in MAIN]
RULE=('P4470 preselected 336 strict different directions and 394 same-color P4469. Development, no new blind claim. '
 'Aligned actual changing span only, noun except organ P. At B5..12 on each selected block replace natural donor '
 'attention o_proj or MLP down_proj output, or both, not residual. Unpatched branch always recomputed. '
 'Compare B5-7 vs B8-12, starting span hs5 donor as positive, cyclic one-coordinate rotation of matched '
 'natural AM differences added to natural recipient at same slots. Restore B28/H6 output on final query only, '
 'or B34 gated product U9998 at final only (separate arms). Test branch-level role in orig model, distinct from '
 'late fixed readout. Exact natural endpoints and scores vs P4470 and P4469; require state5 aligned cue equals donor '
 'throughout. Full vocabulary unique first and donor-minus-own logsumexp change; projection reference = natural '
 'donor minus recipient, not P4470 prefix. Each panel >=20 pairs, state5 >=.50 target and both orders positive. '
 'Joint signal requires both orders AM projection >=.10, AM-roll >=.10 and paired lower>0. No superiority unless '
 'same sign M-A, abs>=.05 and two-sided interval excludes 0 per order, both flower panels. A/M and AM-A-M, '
 'H6 and U9998 losses, joint target cells and protection errors measured separately. 4000 pair draws seed 4471. '
 'Report order, panel and matched controls. Not parameter editing. One GPU 14GiB BF16 CUDA 8x64 3600s, host 9GiB, 8GiB disk.')
def data():
    q=tr.data();prev=read(g.D/'questions.json')
    need(q['snapshot']==prev['snapshot'] and q['design']['choices']==prev['design']['choices'],'snapshot')
    rows=q['cases'];need(len(rows)==336,'main')
    for i,x in enumerate(prev['cases']):
        if x['panel']=='same' and x['strict'] and prev['cases'][i^1]['strict']:
            rows.append(dict(x,case_id='guard.'+x['case_id'],original=i))
    need(len(rows)==730 and len(set(x['case_id'] for x in rows))==730,'total')
    for j,x in enumerate(rows):
        y=rows[j^1];key='P' if x['panel']=='organ' else 'N'
        u={k for k,(s,t) in enumerate(zip(x['ids'],y['ids'],strict=True)) if s!=t}
        need(u and u<=set(x['spans'][key]) and x['spans']==y['spans'] and x['panel']==y['panel'] and
             x['pair']==y['pair'] and ((x['gold']==y['gold'])==(x['panel']=='same')),'pair')
    return q
def make(entry,tag,title,why,hyp,method,rule,q,s,extra,gpu=True):
    p=m.base_plan(entry,[HERE/x for x in ['p4471_early.py','p4470_bridge.py','p4470_transfer.py','p4470_heads.py',
        'p4469_path.py','p4469_cuda.py','p4466_run.py','p4466_address.py','p4464_score.py']+extra],title,why,hyp,method,
        '激活尺度、强制供体造成不自然组合、词形、别名和资料质量、原始能力选择。',rule,'p4471-'+tag,len(q['cases']),q,s,
        dict(layers=list(range(41)),readouts=['noun','part','answer'],batch=8,pad=64,targets=['B28/H6','B34/U9998'],
          boundary='Natural Qwen3. Full aligned role interventions B5..12, final H6 and 9998. First output.'),dict(ref=REF,settings=s))
    p['acquisition'].update(inputs_sha256=digest([x['ids'] for x in q['cases']]),precision='CUDA BF16 SDPA, FP32 output scores' if gpu else 'CPU only')
    p['family_ids']=['plant-4470-modal-flower','plant-alias-organ','plant-usda-flower-fruitseed-4464']
    p['dataset']['exposure']='P4470 and P4469 preselected by previous natural behavior. Development, no new lockbox.'
    if gpu:p['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(p)
    return p,q,s
def design():
    q=data();s=dict(arms=ARMS,ref=REF,ref69=h.REF,seed=4440)
    return make(__file__,'early','P4471 物名与部位早层注意力和 MLP 真实交换，末位 H6 与 9998 复原',
      '检验物名与部位的作用如何在原模型中形成。','B5–12 两支联合的完整输出作用优于错位对照。',
      '等长变量位置分别换自然分支，下游完整重算，比较同色损伤。',RULE,q,s,[])
def prior():
    need(file_sha(h.BASE/'verified_all.json')==REF and file_sha(g.D/'index.json')==h.REF,'source')
    for mod in [g,tr,tr.n,br]:b.prior(mod)
def expected(rows):
    y=np.load(tr.D/'scores.npy',mmap_mode='r')[:,0]
    z=np.load(g.D/'scores.npy',mmap_mode='r')
    return np.vstack([y,z[[x['original'] for x in rows[336:]],0]])
def spanmap(rows):
    cue=np.zeros((len(rows),64),bool)
    for i,r in enumerate(rows):
        cue[i,np.array(r['spans']['P' if r['panel']=='organ' else 'N'])+64-len(r['ids'])]=True
    return cue
def arm(k,l,side):
    name=ARMS[k]
    return name in [side,'AM',side+('57' if l<8 else '812'),'roll']
def run(q,s):
    import torch as t
    import p4440_order as old
    from p4466_address import loggers
    from p4469_cuda import memory
    old.shared=memory;log=loggers(D,3600);old.log=log;t.manual_seed(4440)
    need(min(parent.ram())>=9*2**30 and t.cuda.mem_get_info()[0]>=14*2**30,'quota')
    rt=read(D/'runtime.json');rt.update(seed=4440,shared='IDXGIAdapter3 non-local');save(D/'runtime.json',rt)
    save(D/'questions.json',q)
    rows=q['cases'];n=len(rows);rows=rows+rows[:(-n)%8]
    flip=t.arange(8,device='cuda')^1
    scope=spanmap(rows)
    np.save(D/'scope.npy',scope[:n])
    zone=t.from_numpy(scope).cuda()
    def write(name,items):np.save(D/(name+'.npy'),old.bits(t.cat(items)))
    shots=[]
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        xs=[old.inputs(net,rows[i:i+8]) for i in range(0,len(rows),8)]
        fields=[[x[0]] for x in xs];meta=[x[1:3] for x in xs];del xs
        for l in range(40):
            gather={}
            def store(name,v):gather.setdefault(name,[]).append(v.contiguous().clone())
            if l%4==0:check_write(D,4*2**30)
            with net.block(l) as layer:
                for j,(mask,rot) in enumerate(meta):
                    states=fields[j];z=zone[8*j:8*j+8]
                    real=z if 8*(j+1)<=n else z.clone()
                    if 8*(j+1)>n:real[n-8*j:]=False
                    if l==5:
                        states=[states[0]]*len(CORE)
                        states[8]=t.where(z[:,:,None],states[0][flip],states[0])
                    if l in [28,34]:states=states+states[1:4]
                    if l==28:
                        store('role28',t.stack([x[real] for x in states[:10]],1))
                    nat={}
                    def branch(side):
                        def patch(_,args,y):
                            if k==0:
                                nat[side]=y
                                store(str(l)+side,y[real])
                            elif arm(k,l,side):
                                base=nat[side];donor=base[flip]
                                if k==9:donor=(base.float()+(donor.float()-base.float()).roll(1,-1)).to(base.dtype)
                                return t.where(z[:,:,None],donor,y)
                        return patch
                    def head(_,args):
                        y=args[0]
                        if k==0:nat['H']=y[:,-1,768:896].clone()
                        if 10<=k<=12:
                            y=y.clone();y[:,-1,768:896]=nat['H']
                        heads.append(y[:,-1,768:896].clone())
                        return (y,)
                    def unit(_,args):
                        y=args[0]
                        if k==0:nat['U']=y[:,-1,9998].clone()
                        if k>=13:
                            y=y.clone();y[:,-1,9998]=nat['U']
                        units.append(y[:,-1,9998].clone())
                        return (y,)
                    heads=[];units=[]
                    with ExitStack() as hooks:
                        if 5<=l<=12:
                            hooks.enter_context(layer.self_attn.o_proj.register_forward_hook(branch('A')))
                            hooks.enter_context(layer.mlp.down_proj.register_forward_hook(branch('M')))
                        if l==28:hooks.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(head))
                        if l==34:hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(unit))
                        for k,x in enumerate(states):
                            states[k]=old.apply(layer,x,mask,rot)
                    fields[j]=states
                    if l==28:store('heads',t.stack(heads,1))
                    if l==34:store('units',t.stack(units,1))
                    if l>=5:shots.append((states[0][flip][z]==states[8][z]).all())
                    if l in (4,7,12,24,27,28,33,34,39):
                        store('last'+str(l+1),t.stack([x[:,-1] for x in states],1))
                    if l in (4,7,12):store('role'+str(l+1),states[0][real])
            for name,parts in gather.items():write(name,parts)
            if l>=5:need(t.stack(shots).all().item(),'donor role '+str(l));shots.clear()
            del states,gather
            log('B'+str(l),l+1,41)
        end=t.cat([t.stack([x[:,-1] for x in v],1) for v in fields])[:n]
        del fields
        scores=[]
        for x in end.transpose(0,1):
            out=[]
            for w in x.split(64):
                y=net.logits(t.nn.functional.pad(w,(0,0,0,64-len(w))))[:len(w)].float()
                vals,ix=y.topk(2,1)
                groups=t.stack([t.logsumexp(y[:,c],1) for c in q['design']['choices']],1)
                out.append(t.cat([groups,ix,vals,t.logsumexp(y,1,keepdim=True)],1))
            scores.append(t.cat(out).cpu().numpy())
        np.save(D/'scores.npy',np.stack(scores,1))
        log('done',41,41)
def projections(X,ref,pairs):
    keys,ix=np.unique(pairs,return_inverse=True)
    A=np.zeros((len(keys),X.shape[1]+1))
    np.add.at(A,ix,np.column_stack([X,ref])*ref[:,None])
    draws=np.random.default_rng(4471).multinomial(len(keys),np.full(len(keys),1/len(keys)),4000)@A
    need((draws[:,-1]>0).all(),'reference')
    lo,hi=np.quantile(draws[:,:-1]/draws[:,-1:],[.025,.975],axis=0)
    return h.project(X,ref),lo,hi
def contrasts(d):
    z=[d[:,2]-d[:,1],d[:,3]-d[:,1]-d[:,2],d[:,3]-d[:,9]]
    names=['M-A','interaction','AM-roll']
    for j,k in enumerate(ARMS[10:],10):z.append(d[:,ARMS.index(k.split('_')[0])]-d[:,j]);names.append('loss_'+k)
    return np.column_stack([d,*z]),ARMS+names
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];n=len(rows)
    need(read(D/'questions.json')==q,'inputs')
    a=np.load(D/'scores.npy')
    need(np.array_equal(a[:,0],expected(rows)) and np.isfinite(a).all(),'first parity')
    for l in [5,8,13,28]:
        ref=np.load(br.D/f'span{l:02d}.npy',mmap_mode='r')
        cur=np.load(D/f'role{l}.npy',mmap_mode='r')[:len(ref)]
        need(np.array_equal(cur[:,0] if l==28 else cur,ref),'roles')
    for l in [25,28,29,34,35,40]:
        hs=np.load(tr.n.D/f'main_hs{l:02d}.npy',mmap_mode='r')
        last=np.load(D/f'last{l}.npy',mmap_mode='r')
        need(np.array_equal(last[:336,0],hs[[x['source'] for x in rows[:336]],3]),'position')
    for k in ['heads','units']:
        seq=np.load(D/(k+'.npy'))[:n]
        need(all(np.array_equal(seq[:,i],seq[:,0]) for i in range(seq.shape[1]-3,seq.shape[1])),'reset')
    def key(x):return np.array([r[x] for r in rows])
    Y=key('gold');mate=np.arange(n)^1;T=Y[mate];ids=key('pair')
    pred=b.color(a.reshape(-1,16),q).reshape(a.shape[:2])
    need(np.array_equal(pred[:,0],Y),'baseline')
    d=h.margin(a,Y,T)
    ref=h.margin(np.stack([a[:,0],a[mate,0]],1),Y,T)[:,1]
    z=f64(np.load(D/'units.npy')[:n]);u=z-z[:,:1];uz=z[mate,0]-z[:,0]
    X,names=contrasts(d)
    table=[];stats=[];result={};signs=[]
    for panel in ['new','known','organ','same']:
        condition=key('panel')==panel
        valid=len(np.unique(ids[condition]))>=20 and (pred[condition,8]==T[condition]).mean()>=.5
        ok=True
        for group in ['all','NP','PN']:
            sub=condition if group=='all' else condition&(key('order')==group)
            hit=pred==T[:,None];drop=pred!=Y[:,None]
            if panel!='same':
                beta,lo,hi=projections(X[sub],ref[sub],ids[sub])
                unit=h.project(u[sub],uz[sub]) if uz[sub]@uz[sub]>0 else None
                if group!='all':
                    valid&=bool(beta[8]>0)
                    ok&=bool(beta[3]>=.1 and beta[18]>=.1 and lo[18]>0)
                    if panel!='organ':signs.append(int(beta[16]>=.05 and lo[16]>0)-int(beta[16]<=-.05 and hi[16]<0))
            for j,k in enumerate(names if panel!='same' else ARMS):
                rec=dict(panel=panel,group=group,arm=k,n=int(sub.sum()),pairs=len(np.unique(ids[sub])),
                   hit=None,both=None,damage=None,beta=None,lo=None,hi=None,unit=None)
                if j<len(ARMS):
                    rec.update(hit=int(hit[sub,j].sum()),both=int((sub[::2]&hit[::2,j]&hit[1::2,j]).sum()),damage=int(drop[sub,j].sum()))
                if panel!='same':
                    rec.update(beta=float(beta[j]),lo=float(lo[j]),hi=float(hi[j]),unit=float(unit[j]) if j<len(ARMS) and unit is not None else None)
                stats.append(rec)
        if panel!='same':result[panel]=dict(positive=bool(valid),signal=bool(valid and ok))
    result['order_contrasts']=signs
    result['stronger']='M' if min(signs)>0 else 'A' if max(signs)<0 else None
    for i,x in enumerate(rows):
        table.append(dict(case_id=x['case_id'],panel=x['panel'],pair=x['pair'],order=x['order'],own=int(Y[i]),other=int(T[i]),
             first=pred[i].tolist(),margin=d[i].tolist(),natural=float(ref[i]),z=z[i].tolist()))
    return result,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,8)
