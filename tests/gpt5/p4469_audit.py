"""P4469 offline audit. Reconstruct last-position B25 attention in float64 and re-score raw outputs."""
from threadpoolctl import threadpool_limits
from scipy.special import softmax,logsumexp
import p4469_path as g
from p4469_path import BASE,NAMES,np,m,need,Path,HERE,src,host,read,save,digest,file_sha,validate_plan,b,execute,f64,HUES
from p4467_shared import logger
ROOT=BASE/'audit';D=ROOT/'local';PF=ROOT/'preflight.json'
C=g.D;idx=NAMES.index
RULE=('Frozen contrasts per P4469 path. No GPU. Audit source hashes and BF16 written values. Recompute '
 'B25 softmax at own fixed query for own and other prefix using native rotated keys, values and own self. '
 'Check relative RMS discrepancy to native SDPA concatenated heads <1%, mathematical midpoint '
 'decomposition residual <1e-10. Compare signed donor-minus-recipient logsumexp changes against full '
 'on paired same-order strict rows, through-origin projection, 4000 paired bootstrap draws by unordered '
 'species pair, plus leave-one-family-out. Positive arm technical gate >=.50 adoption over >=20 pairs. '
 'Early KV primary >=.50 projection and >.10 over matched in each order, lower 95% paired gain >0. '
 'Early V over K if paired lower positive in both, not an additive share of storage. '
 'Other heads, windows and 9998 vs adjacent 9997 clamp and injection descriptive. '
 'Log first changes vs matching parent, strict same-color loss and all prompts separately. Not editing. '
 'Prespecified illustration ARME vs RAFL2. Selection on old responses, not replication. CPU only 900s 1GiB.')
def design():
    prev,q,s=g.design()
    parent=dict(plan=digest(prev),acquisition=read(g.PF)['acquisition_key'],data=g.REF)
    plan=m.base_plan(__file__,[HERE/'p4469_path.py',HERE/'p4469_cuda.py',HERE/'p4469_pairs.py',HERE/'p4466_run.py'],
        'P4469 B25 注意力复算与分层交换、单元钳制的方向效应及保护核验',
        '用真实干预分开前文读取、门控响应和首步改变。','早段交换足以稳定恢复全程效应的一半。',
        '按同物种对复算干预相对全程回读的分差及区间。','已暴露、家族相关、色词组合偏置、混合域。',
        RULE,'p4469-audit',len(q['cases']),q,s,dict(layers=list(range(25,41)),readouts=['answer'],targets=['B34/U9998'],
        boundary='Stored QKV and BF16 product only. FP64 audit.'),parent)
    plan['acquisition'].update(inputs_sha256=digest([z['ids'] for z in q['cases']]),precision='CPU double on saved BF16')
    validate_plan(plan)
    return plan,q,s
def prior():
    b.prior(g)
    need(read(C/'questions.json')==g.design()[1],'input')
def load(name):return np.load(C/(name+'.npy'),mmap_mode='r')
def attention(q,log):
    rows=q['cases'];table=[]
    heads=load('heads');K=load('keys');V=load('values');Q=load('query')
    with np.load(C/'zones.npz') as f:valid=f['all'].copy();N=f['noun'];P=f['part'];T=f['suffix']
    valid[:,-1]=True
    for start in range(0,len(rows),16):
        t=slice(start,start+16)
        x=f64(Q[t]);k=f64(K[t]);v=f64(V[t]);h=f64(heads[t]).reshape(len(x),2,40,128)
        alt=np.arange(len(x))^1
        def other(x):
            r=x[alt];r[:,:,-1]=x[:,:,-1];return r
        def dot(a,v):return np.einsum('nhp,nhpd->nhd',a,v)
        def a(k):
            y=np.einsum('nhd,nhpd->nhp',x,k)/np.sqrt(128.)
            return softmax(np.where(valid[t,None,:],y,-np.inf),axis=-1)
        k0,k1=[np.repeat(y,5,1) for y in (k,other(k))]
        a0,a1=a(k0),a(k1)
        v0,v1=[np.repeat(y,5,1) for y in (v,other(v))]
        base=dot(a0,v0);cross=dot(a1,v1);dy=cross-base
        key=dot(a1-a0,(v0+v1)*.5);value=dot((a0+a1)*.5,v1-v0)
        need(np.max(np.abs(key+value-dy))<1e-10,'attention identity')
        def ip(x,y):return (x*y).sum(-1)
        diff=np.stack([base,cross],1)-h
        stats=[ip(dy,dy),ip(key,dy),ip(value,dy),ip(diff,diff).sum(1),ip(h,h).sum(1)]
        for zone in (N,P,T):
            z=zone[t,None,:]
            stats.append(ip(dot(a1*z,v1)-dot(a0*z,v0),dy))
        table.append(np.stack(stats,-1))
        if start%160==0:log('attention',start+len(x),len(rows))
    matrix=np.concatenate(table)
    err=float(np.sqrt(matrix[:,:,3].sum()/matrix[:,:,4].sum()))
    need(err<.01,'SDPA')
    np.save(D/'head_checks.npy',matrix)
    return err
def run(q,s):
    log=logger(D,900)
    error=attention(q,log)
    save(D/'receipt.json',dict(source=file_sha(C/'index.json'),error=error))
    log('attention_done',len(q['cases']),len(q['cases']))
def ratio(a,b):
    den=float((b*b).sum())
    return float((a*b).sum()/den) if den>0 else None
def report_contrast(x,mask,pair,families):
    ids,groups=np.unique(pair[mask],return_inverse=True)
    z=x[mask];ref=z[:,1]
    summ=np.zeros((len(ids),len(NAMES)))
    np.add.at(summ,groups,z*ref[:,None])
    samples=np.random.default_rng(4469).multinomial(len(ids),np.full(len(ids),1./len(ids)),4000)
    boot=samples@summ
    need((boot[:,1]>0).all(),'positive control support')
    boot/=boot[:,1:2]
    means=summ.sum(0);means/=means[1]
    fams=[set(families[i]) for i in ids]
    loo=np.array([summ[[name not in v for v in fams]].sum(0) for name in sorted(set.union(*fams))])
    loo/=loo[:,1:2]
    def comp(a,b):
        i,j=idx(a),idx(b)
        lo,hi=np.quantile(boot[:,i]-boot[:,j],[.025,.975])
        return dict(mean=float(means[i]-means[j]),lower=float(lo),upper=float(hi),leave_family_min=float((loo[:,i]-loo[:,j]).min()))
    return dict(n=int(mask.sum()),pairs=len(ids),KV=comp('early_kv','base'),gain=comp('early_kv','early_matched'),
        V_over_K=comp('early_v','early_k'),noun_vs_matched=comp('full_noun','full_matched'),
        V_over_K_full=comp('full_v','full_k'),loss_clamp=comp('all','clamp'),insert=comp('inject','base'),
        loss_control=comp('all','clampAlt'),insert_control=comp('injectAlt','base'))
def bf(x):
    tmp=np.array(x,dtype='f4').view('u4')
    return ((tmp+32767+((tmp>>16)&1))>>16).astype('u2')
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];n=len(rows);mate=np.arange(n)^1
    ref=read(D/'receipt.json')
    need(ref['source']==file_sha(C/'index.json'),'index')
    logits=load('scores').astype(float);tokens=f64(load('tokens'))
    choices=q['design']['choices'];edges=np.cumsum([0]+list(map(len,choices)))
    S=np.stack([logsumexp(tokens[:,:,i:j],axis=-1) for i,j in zip(edges,edges[1:])],-1)
    need(np.max(abs(S-logits[:,:,:11]))<5e-6,'scores')
    pred=b.color(logits.reshape(-1,16),q).reshape(n,-1)
    gold=np.array([v['gold'] for v in rows]);target=gold[mate]
    pair=np.arange(n)//8
    families=[(rows[i]['family'],rows[i+1]['family']) for i in range(0,n,8)]
    def tags(key):return np.array([x[key] for x in rows])
    ok=tags('strict')&tags('strict')[mate]
    diff=tags('panel')=='different';same=(tags('panel')=='same')&ok;strict=diff&ok
    need(np.all(pred[ok,0]==gold[ok]),'pair eligibility')
    ar=np.arange(n)
    margin=S[ar,:,target]-S[ar,:,gold]
    change=margin-margin[:,0:1]
    full=change[:,1]
    colors=S-S[:,:1];colors-=colors.mean(2,keepdims=True)
    original=load('pre');write=load('written')
    gate=f64(load('silu'));up=f64(load('up'))
    need(np.array_equal(bf(gate*up),original),'bf16 product')
    patch=np.array(original)
    for k,cl,ins in [(1,'clamp','inject'),(0,'clampAlt','injectAlt')]:
        need(np.array_equal(original[:,idx(cl)],original[:,1]) and np.array_equal(original[:,idx(ins)],original[:,0]),'before')
        patch[:,idx(cl),k]=original[:,0,k];patch[:,idx(ins),k]=original[:,1,k]
    need(np.array_equal(patch,write),'written')
    z=f64(write)[:,:,1];z-=z[:,0:1].copy()
    aa=gate[:,:2,1];uu=up[:,:2,1]
    dg=(aa[:,1]-aa[:,0])*uu.mean(1);du=(uu[:,1]-uu[:,0])*aa.mean(1)
    need(np.allclose(dg+du,aa[:,1]*uu[:,1]-aa[:,0]*uu[:,0]),'product identity')
    ref.update(gate=ratio(dg[strict],z[strict,1]),up=ratio(du[strict],z[strict,1]))
    head=np.load(D/'head_checks.npy')[strict].sum(0)
    def summarize(a):return {k:float(a[i]/a[0]) for k,i in [('key',1),('value',2),('name',5),('part',6),('suffix',7)]}
    ref.update(B25=summarize(head.sum(0)))
    src.write_csv(D/'heads.csv',[dict(head=i,group=i//5,energy=float(v[0]),**summarize(v)) for i,v in enumerate(head)])
    ref['orders']={label:report_contrast(change,strict&(tags('order')==label),pair,families) for label in ['NP','PN']}
    ref['total']=report_contrast(change,strict,pair,families)
    ref['pass_control']=read(C/'conclusion.json')['passed']
    ref['pass_early']=ref['pass_control'] and all(v['KV']['mean']>=.5 and v['gain']['mean']>.1 and v['gain']['lower']>0 for v in ref['orders'].values())
    ref['early_V_gt_K']=ref['pass_control'] and all(v['V_over_K']['lower']>0 for v in ref['orders'].values())
    results=[]
    for label,mask in [('strict',strict),('all_diff',diff),('strict_genus',ok&(tags('genus')==tags('genus')[mate])&~same),
       ('four',diff&np.repeat(ok.reshape(-1,8).all(1),8)),('NP',strict&(tags('order')=='NP')),('PN',strict&(tags('order')=='PN')),
       ('same',same),('common',strict&(tags('name')=='common')),('scientific',strict&(tags('name')=='scientific'))]:
        for j,arm in enumerate(NAMES):
            base=1 if arm.startswith('clamp') else 0
            winner=pred[:,j];hits=winner==target
            both=hits[::2]&hits[1::2]&mask[::2]
            results.append(dict(group=label,arm=arm,n=int(mask.sum()),pairs=len(set(pair[mask])),adopt=int(hits[mask].sum()),
                both=int(both.sum()),retain=int((winner==gold)[mask].sum()),change_winner=int((winner[mask]!=pred[mask,base]).sum()),
                donor_lost=int((mask&(pred[:,base]==target)&~hits).sum()),donor_gained=int((mask&(pred[:,base]!=target)&hits).sum()),
                tie=int((logits[mask,j,13]==logits[mask,j,14]).sum()),mean=float(change[mask,j].mean()),
                projection=ratio(change[mask,j],full[mask]),z9998=ratio(z[mask,j],z[mask,1]),
                mean_abs_delta=float(abs(change[mask,j]-change[mask,base]).mean()),
                hue11=ratio(colors[mask,j],colors[mask,1]),resid=float(np.linalg.norm(colors[mask,j]-colors[mask,1])/np.linalg.norm(colors[mask,1]))))
    table=[]
    for i,x in enumerate(rows):
        table.append(dict(case_id=x['case_id'],other=rows[i^1]['case_id'],pair=int(pair[i]),panel=x['panel'],order=x['order'],strict=bool(ok[i]),
                target=HUES[target[i]],own=HUES[gold[i]],first=pred[i].tolist(),margin=margin[i].tolist(),delta_z=z[i].tolist()))
    return ref,table,results
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior)
