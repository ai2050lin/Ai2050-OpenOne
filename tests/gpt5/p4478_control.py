"""Reanalyse exposed templates: same features without U9998 gate and one-to-one matching control."""
import p4478_sentence as sent
from p4478_sentence import (th,tr,fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,make)
from scipy.optimize import linear_sum_assignment
ROOT=BASE/'control';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='d77d64985810830e9c797f0cd61dc56d46f1170d719dfcc4fea50221085a13ce'
RULE=('After both templates. Post hoc; no new prompts. CPU 1GiB 1200s. Same exact old 1360 interpolated responses, '
 'same 5120 readout features per branch and H AND part criterion. Compare raw B34 pre-MLP x to SiLU(g9998)x '
 'at threshold .50. Factor contributions by scientific and common names; compare supplied, row-best, Hungarian '
 'max sum on same hs32WD matrix with independently permuted columns (seed 4478), and shuffled. All main guards '
 'unchanged per frame. For 85 same-reference dyads require both directions on both. Check target losses at P,H,'
 'B34 independently and using oracle part label only for diagnosis. Signed gap for identity min(H,B34) on flowers. '
 'No causal or counterfactual weight claims. Estimate paired by family given fixed assignments and gallery.')
def design():
    plan,q,s=make(__file__,'control','P4478 比较未门控的 B34 输入和第 9998 门控，并定位整句失效环节',
      '固定训练量与原生行数时，第 9998 号的门控值在不同名称和部位的定位上有额外收益。',
      '复算去门控的等维对照，并用同一名称分数区分首位匹配和全体一一匹配。',
      RULE,sent.data(),dict(seed=4478,ref=REF,earlier=th.REF),['p4478_lock.py','p4478_fresh.py','p4478_transfer.py',
      'p4478_threshold.py','p4478_sentence.py'],False,[28,30,32,34],'All frames exposed. External readouts only.')
    plan['dataset']['exposure']='All questions and exposures known. No confirmatory inference.'
    validate_plan(plan);return plan,q,s
def prior():
    need(file_sha(sent.D/'index.json')==REF and read(sent.D/'main_gate.json')['passed'],'prior')
    for m in [sent,th,tr,fit]:b.prior(m)
def controls():
    S=np.load(n.D/'retrieval.npz')['hs32WD'].mean(0)
    rng=np.random.default_rng(4478);cols=rng.permutation(340)
    order,j=linear_sum_assignment(S[:,cols],maximize=True)
    need(np.array_equal(order,np.arange(340)) and S.argmax(1).tolist()==read(fit.D/'anchors.json')['pick'],'match')
    return dict(supplied=order,auto=S.argmax(1),assign=cols[j],shuffle=rng.permutation(340))
def state(d,tag):
    if tag in ['A','H']:return f64(np.load(d/('main_hs28.npy' if tag=='A' else 'main_hs30.npy'),mmap_mode='r')[:,-1])
    raw=np.load(d/'main_address.npz');x=f64(raw['x']);g=f64(raw['gate'])
    return x if tag=='X' else x*(g/(1+np.exp(-g)))[:,None]
def dictionary():
    st=read(fit.D/'anchors.json');words=np.array([v['noun'] for v in p.data()['cases']])
    return (words[:,None]==np.array(st['latin']+st['common'])).astype(float)
def decompose(a,ix,sel):return a[ix]+a[340+sel[ix]]
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,1200);log('derive',0,3)
    np.savez(D/'mapping.npz',**controls());Y=dictionary()
    need((Y.sum(0)==2).all() and (Y.sum(1)==1).all(),'names')
    for i,k in enumerate(['H','Z','X']):
        V=state(n.D,k)
        K=V@V.T;u=fit.la.cho_solve(fit.la.cho_factor(K),Y).T@V
        need(abs(u@V.T-Y.T).max()<1.e-7,'equal interpolation')
        np.save(D/f'{k}.npy',u)
        log(k,i+1,3)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    maps=controls();st=read(fit.D/'anchors.json');names=np.array(st['latin']);allix=np.arange(340)
    for k,v in maps.items():need(np.array_equal(v,np.load(D/'mapping.npz')[k]),'map')
    stats=[];tab=[];out={};bank={};side=np.load(lock.D/'part.npz')
    for mod,pre in [(fresh,th),(sent,sent)]:
        frame=mod.ROOT.name
        rows=[v for v in read(mod.D/'questions.json')['cases'] if v['stage']=='main']
        original={(v['mode'],v['taxon']):v['full'] for v in lines(pre.D) if v['method']=='StepHZ'}
        sample=[v for v in rows if v['field']=='flower' and v['name']=='taxon' and v['order']=='PN' and v['set']=='main']
        ix=np.array([st['latin'].index(v['taxon']) for v in sample]);m=len(ix)
        need(m==(340 if mod==fresh else 170),'target')
        fam=np.array([v['family'] for v in sample]);same=np.array([v['panel']=='same' for v in sample])
        names0=np.array([v['taxon'] for v in rows]);flower=np.array([v['field']=='flower' for v in rows])
        own=(names[ix,None]==names0)&flower
        P=state(mod.D,'A')@side['w']-side['offset']>=.5
        raw={tag:np.load(D/f'{tag}.npy')@state(mod.D,tag).T for tag in ['H','Z','X']}
        for mode,sel in maps.items():
            H=decompose(raw['H'],ix,sel)
            for tag in ['Z','X']:
                M=decompose(raw[tag],ix,sel)
                hit=lambda x:np.all(~own|x,axis=1)
                valid=lambda x:np.all(x==own,axis=1)
                B=np.minimum(H,M);on=B>=.50
                gap=np.where(own,B,np.inf).min(1)-np.where(~own&flower,B,-np.inf).max(1)
                truth=valid(on&P)
                if mode in ['auto','supplied'] and tag=='Z':
                    need([original[mode,t] for t in names[ix]]==truth.tolist(),'reconstruction')
                ok=dict(mapping=sel[ix]==ix,p=hit(P),h=hit(H>=.50),branch=hit(M>=.50),both=hit(on),
                    target=hit(on&P),oraclepart=valid(on&flower),gap=gap>0,full=truth)
                if mod==fresh:bank[mode,tag]=truth
                ok['joint']=bank[mode,tag][ix]&truth
                for i,t in enumerate(names[ix]):
                    tab.append(dict(frame=frame,mode=mode,branch=tag,taxon=str(t),alias=st['common'][sel[ix[i]]],
                       margin=float(gap[i]),**{('b34' if name=='branch' else name):bool(v[i]) for name,v in ok.items()}))
                for group,g in [('all',allix[:m]>=0),('same',same)]:
                    stats.append(dict(frame=frame,mode=mode,branch=tag,group=group,n=int(g.sum()),
                       **{('b34' if name=='branch' else name):int(v[g].sum()) for name,v in ok.items()},
                       dyads=int(truth[g].reshape(-1,2).all(1).sum()),jointpairs=int(ok['joint'][g].reshape(-1,2).all(1).sum())))
                if tag=='Z':prev=truth
                else:out[frame+'_'+mode]=dict(gain=ci(prev.astype(float)-truth,fam),wins=int((prev&~truth).sum()),losses=int((truth&~prev).sum()))
    return out,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
