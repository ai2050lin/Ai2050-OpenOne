"""P4474. Paired genus control using the SAME target species, family omissions and feature mask."""
import networkx as nx
import p4474_address as ad
from p4474_address import (r,f,m,np,BASE,late,unit,bias,k,LS,read,save,need,src,execute,file_sha,lines,HERE,b,ci,
    natural,make,threadpool_limits,delta,floats,check_write,parent,HUES)
ROOT=BASE/'genus';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='a51198588b3a73883af507df19cc39b75dc9baf4ff01f1fbf44e9b1f426f8489'
NAMES=['within','across','cross2']
MODES=['mid','quarter','half','full','wrong']
ARMS=['base']+[j+'_'+v for j in NAMES for v in MODES]+['within_sham','within_shamrev','within_self']
RULE=('Post hoc follow-up of negative same-genus rescue. Use same targets for within vs other genus, same colour '
 'and both name types, common-scientific tokens disjoint. Maximum number disjoint two-dyad blocks, common frame '
 'and order. Omit both genera families and all touching dyads on selecting 8 heads and 1024 units by original '
 'signed projection. Each 4-taxon block uses identical mask. Species differs by bit2 within genus or bit4 or '
 'bit6 across genera, opposite script by bit1. For each comparator, clamp to same-script midpoint then '
 'add correct alternate-script half-difference at 1/4,1/2,1 x matched W output length or -1. '
 'Within genus also unrelated same-colour pair of other genus alternate-script direction at both signs. '
 'Check projected BF16 doses to 5% RMS incl sham. Identical self restoration and parity. '
 'Primary: pooled R difference across (both diagonals equally) minus within >=.20, positive lower95 by 4000 '
 'block draws 4474 and positive in >=75% blocks. Require >=6 blocks descriptive and 20 blocks for promotion. '
 'Half-dose within: require R>=.10 and positive lower vs midpoint, correct full must beat mean +- sham '
 'at positive lower for specificity. Quarter, gap, damage and neuron secondary. Different native energy '
 'across comparators, and shared lexical stems can confound; no edit. 1800s CUDA 11GiB disk 2GiB host 9GiB.')
def match():
    _,q,s=late.design();rows=q['cases'];ids=s['ids']
    pool=[i for i in range(40) if rows[4*i]['genus']==rows[4*i+2]['genus']]
    g=nx.Graph()
    for i in pool:
        for j in pool:
            if i>=j:continue
            x,y=rows[4*i],rows[4*j]
            if x['genus']==y['genus'] or any(x[v]!=y[v] for v in ['order','form','gold']):continue
            u=[rows[4*z+h] for z in [i,j] for h in range(4)]
            if any(k.p.toks(a)&k.p.toks(b0) for a in u[::2] for b0 in u[1::2]):continue
            cost=sum(abs(len(a['ids'])-len(b0['ids'])) for a in u[:4] for b0 in u[4:] if a['name']==b0['name'])
            g.add_edge(i,j,weight=-cost)
    blocks=sorted([sorted(pair) for pair in nx.max_weight_matching(g,maxcardinality=True)])
    idx=[z for block in blocks for i in block for z in range(4*i,4*i+4)]
    subjects=[rows[i] for i in idx]
    return dict(design=q['design'],snapshot=q['snapshot'],cases=subjects),dict(ref=REF,ids=[ids[i] for i in idx],
        blocks=blocks,seed=4440,arms=ARMS,nx=nx.__version__)
def design():
    q,s=match()
    return make(__file__,'genus','P4474 同一物种换同属及异属同色邻居的配对复核',
        '控制物种集合后，近邻仍比异属对象难以复原，半剂量可能减少误伤。',
        '四物两属两名称，三种配对用同一连接，另一个属的同色差向量双向对照。',RULE,q,s,
        ['p4474_native.py','p4474_forecast.py','p4474_rescue.py','p4474_address.py'],True,list(range(12,41)),
        'hs12 replay, terminal pre-O and down input special clamping at family-excluded mask.')
def prior():
    need(file_sha(ad.D/'index.json')==REF,'address')
    b.prior(ad);ad.prior()
def masks(s):
    folds=read(f.D/'folds.json')
    use=[np.intersect1d(folds[i],folds[j]) for i,j in s['blocks']]
    need(len(use)>=6 and min(map(len,use))>=20,'coverage')
    ix={}
    for j in 'AM':
        c=np.column_stack([np.load(m.D/f'{l}{j}.npz')['c'] for l in LS])
        ix[j]=np.stack([np.argsort(-c[t].mean(0,dtype=float),kind='stable')[:f.BUDGET[j]] for t in use])
    return ix,use
def clamp(t,mod,l,j,ix,ids,record):
    w=40 if j=='A' else 17408
    a,c=np.where(ix[j]//w+12==l)
    if not len(a):return {}
    active=np.zeros((len(ix[j]),w),bool);active[a,ix[j][a,c]%w]=True
    if j=='A':active=np.repeat(active,128,axis=1)
    mask=t.from_numpy(np.repeat(active,8,0)).cuda()
    orig=t.from_numpy(floats(np.load(m.D/f'{l}{j}.npz')['x'][ids])).cuda()
    idx=t.arange(len(ids),device='cuda')
    W=mod.weight.float()
    def norm(x):return ((x*mask)@W.T).norm(dim=1,keepdim=True)
    out={}
    for group,offset in zip(NAMES,[2,4,6]):
        mid=(orig+orig[idx^offset])*.5
        d=orig-mid
        energy=norm(d)
        def signal(z):
            ref=energy[idx^z]
            return d[idx^z]*t.where(ref>0,energy/ref,0)
        v=signal(1)
        edits=dict(mid=mid,quarter=mid+.25*v,half=mid+.5*v,full=mid+v,wrong=mid-v)
        if offset==2:
            u=signal(5)
            edits.update(sham=mid+u,shamrev=mid-u,self=orig)
        baseline=mid.bfloat16().float()
        for mode,z in edits.items():
            name=group+'_'+mode
            out[name]=(mask,z.bfloat16())
            record[name].append(norm(z.bfloat16().float()-baseline).flatten())
        record[group+'_own'].append(norm(orig-baseline).flatten())
    return out
def run(q,s):
    t,old,log=m.n.runner(D,1800,11);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];ids=s['ids'];size=len(rows)
    save(D/'questions.json',q)
    ix,use=masks(s);np.savez(D/'picks.npz',**ix)
    save(D/'folds.json',[x.tolist() for x in use])
    rec={name:[] for name in ARMS[1:]+[x+'_own' for x in NAMES]}
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        h=t.from_numpy(np.load(m.D/'prefix12.npy',mmap_mode='r')[ids]).view(t.bfloat16).cuda()
        fields=[[v] for v in h.split(8)]
        meta=[old.inputs(net,rows[i:i+8])[1:3] for i in range(0,size,8)]
        for l in range(12,40):
            hs=[];units=[]
            if l%6==0:check_write(D,2**30)
            with net.block(l) as layer:
                handles=[]
                def pre(edits):
                    def hook(_,args):
                        z=args[0]
                        if a in edits:
                            mask,v=edits[a]
                            z[:,-1]=t.where(mask[cut],v[cut],z[:,-1])
                        return (z,)
                    return hook
                def track(_,args):tr.append(args[0][:,-1,9998].clone())
                if l in LS:
                    for key,mod in [('A',layer.self_attn.o_proj),('M',layer.mlp.down_proj)]:
                        patch=clamp(t,mod,l,key,ix,ids,rec)
                        if patch:handles.append(mod.register_forward_pre_hook(pre(patch)))
                if l==34:handles.append(layer.mlp.down_proj.register_forward_pre_hook(track))
                for j,(mask,rot) in enumerate(meta):
                    cut=slice(j*8,j*8+8);X=fields[j];tr=[]
                    if l==12:X=X*len(ARMS)
                    for i,a in enumerate(ARMS):X[i]=old.apply(layer,X[i],mask,rot)
                    fields[j]=X
                    if tr:units.append(t.stack(tr,1))
                    if l in [25,29,30,31,32,33,34,35,40]:hs.append(t.stack([x[:,-1] for x in X],1))
                for handle in handles:handle.remove()
            if hs:np.save(D/f'last{l+1}.npy',old.bits(t.cat(hs)))
            if units:np.save(D/'units.npy',old.bits(t.cat(units)))
            log('B'+str(l),l-11,29)
        np.savez(D/'dose.npz',**{tag:t.stack(v).cpu().numpy() for tag,v in rec.items()})
        np.save(D/'scores.npy',r.logits(t,net,t.cat(hs)));log('done',29,29)
def compare(x):
    e=((x-x[:,0:1])**2).sum(2)
    n=len(e)//8
    sim=np.random.default_rng(4474).integers(n,size=(4000,n))
    def agg(z):
        v=z[sim].sum(1)
        return [float(z.sum()),*np.quantile(v,[.025,.975]).tolist()]
    def pair(name,mode):return e[:,ARMS.index(name+'_'+mode)].reshape(n,8).mean(1)
    def effect(label,mode):
        if label=='within':return pair(label,mode)
        return .5*(pair('across',mode)+pair('cross2',mode))
    def R(label,mode):
        base=effect(label,'mid');after=effect(label,mode)
        def frac(a,b):return 1-b.sum(-1)/np.maximum(a.sum(-1),1e-15)
        return np.r_[frac(base,after),frac(base[sim],after[sim])],1-after/np.maximum(base,1e-15)
    def band(y):return [float(y[0]),*np.quantile(y[1:],[.025,.975]).tolist()]
    answers={}
    for label in ['within','outside']:
        answers[label]={mode:band(R(label,mode)[0]) for mode in MODES[1:]}
        answers[label]['mid_rms']=float(np.sqrt(effect(label,'mid').mean()))
    a,b0=R('within','full');c,d=R('outside','full')
    answers['gap']=band(c-a)
    answers['blocks']=[dict(i=i,within=float(b0[i]),outside=float(d[i])) for i in range(n)]
    answers['positive']=int(sum(d>b0))
    answers['sham_saving']=agg((.5*(pair('within','sham')+pair('within','shamrev'))-pair('within','full'))/n)
    answers['signal']=bool(answers['gap'][0]>=.20 and answers['gap'][1]>0 and answers['positive']>=.75*n)
    half=answers['within']['half']
    answers['half_ok']=bool(half[0]>=.1 and half[1]>0)
    return answers
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];L=len(rows);raw=np.load(D/'scores.npy')
    ix,folds=masks(s)
    need(read(D/'questions.json')==q and read(D/'folds.json')==[x.tolist() for x in folds],'questions')
    need(all(np.array_equal(np.load(D/'picks.npz')[j],ix[j]) for j in 'AM'),'ranking')
    for i in [0,len(ARMS)-1]:
        need(np.array_equal(raw[:,i,:15],natural(rows)[:,:15]),'base')
        for l in (25,29,30,31,32,33,34,35,40):
            need(np.array_equal(np.load(D/f'last{l}.npy')[:,i],natural(rows,l)[:,3]),'hs parity')
    pred=b.color(raw.reshape(-1,16),q).reshape(L,-1)
    y=np.array([v['gold'] for v in rows])
    gap=late.g.margins(raw,y)
    z=floats(np.load(D/'units.npy')).astype(float)
    x=raw[:,:,:11].astype(float);x-=x.mean(2,keepdims=True)
    da={a:float(np.linalg.norm(v.astype(float))/np.sqrt(L)) for a,v in np.load(D/'dose.npz').items()}
    bad=[]
    for arm in ARMS[1:]:
        name,mode=arm.split('_')
        if mode=='mid':continue
        alpha=dict(quarter=.25,half=.5).get(mode,1.)
        if abs(da[arm]/(da[name+'_own']*alpha)-1)>.05:bad.append(arm)
    report=dict(dose=da,bad_dose=bad,hue=compare(x),gap=compare(gap[:,:,None]),z=compare(z[:,:,None]),n=L//8)
    report['eligible']=bool(len(s['blocks'])>=20 and not bad)
    tab=[dict(case_id=v['case_id'],noun=v['noun'],gold=int(y[i]),block=i//8,first=pred[i].tolist(),margin=gap[i].tolist(),
              z=z[i].tolist(),dev=np.linalg.norm(x[i]-x[i,0],axis=1).tolist()) for i,v in enumerate(rows)]
    stats=[dict(arm=a,dose=da.get(a),damage=int(sum(pred[:,j]!=y)),invalid=int(sum(pred[:,j]<0)),
                 dist=float(np.linalg.norm(x[:,j]-x[:,0])/np.sqrt(L))) for j,a in enumerate(ARMS)]
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,2)
