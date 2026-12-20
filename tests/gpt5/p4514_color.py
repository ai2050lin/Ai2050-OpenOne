"""A frozen 11-group readout, true plant reference, frequency baseline and family-held probe."""
from p4514_base import *
COL=BASE14/'color'
SPECC=dict(question='Where does flower color become readable in natural states? Does scoring the known flower reference generalize beyond name form and a frequency prior? Reuse only saved fields. Distinguish model prediction from reference.',
    lens='Read 11 original score groups with the actual final RMS norm and vocabulary rows on hs[0..40] at last name, flower cue and last column. No fitting of those weights. Verify final lens max error <=.15 and top agreement>=.995 with native BF16 (CPU last-projection small summation differences). Diagnostic at earlier sites only.',
    probe='For each site and layer independently, normalize within name register against other-family card mean, train ridge kernel vs one-hot references on card of other families, both registers together. Lambda .25 relative to mean diagonal; use same trained map on each frame. Compare majority from other-family card, trigram and mean embedding. Native-coordinate and fitted results never substituted for original scores.',
    gate='Natural 11-group lens must predict original model top>=.80 and achieve >=.10 improvement over training majority in macro recall of 8 observed reference colors in each frame, with positive family lower for improvement. Probe must beat all 3 controls by >=.05 and positive lower on macro each frame. Scan descriptive. Candidate requires three consecutive layers. Macro averages colors equally; freeze inverse frequency weights at observed genus counts for paired resampling. Label for genus held with entire family. No other task or factual write.')
def native_weights(q):
    from safetensors import safe_open
    root=grid.parent.MDL;sh=q['snapshot']['hashes']
    for f in ['config.json','model.safetensors.index.json']:
        need(file_sha(root/f)==sh[f],f)
    ix=read(root/'model.safetensors.index.json')['weight_map'];f=ix['lm_head.weight']
    need(f==ix['model.norm.weight'] and file_sha(root/f)==sh[f],'readout shard')
    cfg=read(root/'config.json')
    import torch as t
    t.set_num_threads(3)
    groups=q['design']['choices'];lengths=list(map(len,groups));ids=sum(groups,[])
    with safe_open(root/f,framework='pt',device='cpu') as s:
        norm0=s.get_tensor('model.norm.weight').clone()
        w=s.get_tensor('lm_head.weight')[ids].contiguous()
    def apply(x):
        h=t.from_numpy(np.ascontiguousarray(x)).float()
        h=(h*(h.square().mean(-1,keepdim=True)+cfg['rms_norm_eps']).rsqrt()).to(t.bfloat16)*norm0
        z=(h.float()@w.float().T).to(t.bfloat16).float()
        return t.stack([a.logsumexp(-1) for a in z.split(lengths,-1)],-1).numpy()
    return apply,f
def lab14(q):
    labels=grid14(q)['y'];f=fam(q)
    y=np.eye(11)[labels];cnt=np.bincount(labels,minlength=11)
    return labels,y,cnt,1/cnt[labels],f
def probe14(x,y,f):
    # x frame, genus, species, register, dim. Gram rows ordered by register for mean removal.
    x=units14(x).reshape(3,340,-1)
    base=x[0];n=340
    kernel=(x.reshape(3*n,-1)@base.T).astype(float)
    labels=y.repeat(4,0)
    scores=np.zeros((3*n,11))
    # Center on training examples within each register. Closed form of row squared norms via trace.
    reg=np.arange(n)%2
    for i in np.unique(f):
        train=np.where(np.repeat(f!=i,4))[0];test=np.where(np.tile(np.repeat(f==i,4),3))[0]
        mu=labels[train].mean(0)
        k=kernel[np.ix_(train,train)];a=kernel[np.ix_(test,train)]
        t=reg[train];r=reg[test%n]
        mean=np.array([k[t==j].mean(0) for j in [0,1]])
        small=np.stack([mean[:,t==j].mean(1) for j in [0,1]],1)
        centered=k-mean[t]-mean[t].T+small[t[:,None],t[None,:]]
        rows=np.stack([a[:,t==j].mean(1) for j in [0,1]],1)
        val=a-mean[r]-rows[:,t]+small[r[:,None],t[None,:]]
        ridge=.25*max(np.trace(centered)/len(train),1e-7)
        centered.flat[::len(train)+1]+=ridge
        scores[test]=mu+val@np.linalg.solve(centered,labels[train]-mu)
    return scores.reshape(3,85,2,2,11)
def best14(z):
    return np.where((z==z.max(-1,keepdims=True)).sum(-1)==1,z.argmax(-1),-1)
def read14(q,log):
    raw,full,stable=baseline14(q);g=grid14(q);lens,shard=native_weights(q)
    labels,y,cnt,w,f=lab14(q);draw=draw14(f)*w;draw/=draw.sum(1,keepdims=True)
    ref=best14(raw[...,:11]);m=np.stack([y[f!=h].sum(0) for h in f])
    prior=np.broadcast_to(m.argmax(1)[None,:,None,None],ref.shape)
    controls={'prior':prior}
    for k,x in [('spell',spell14(g)['letters']),('embed',f64(load_trace(0)['name']).reshape(2,85,2,2,2,-1)[0,:,0])]:
        controls[k]=best14(probe14(np.repeat(x[None].astype('f'),3,axis=0),y,f))
    def correct(z):return (z==labels[None,:,None,None]).mean((2,3))
    ctr=np.stack([correct(a) for a in controls.values()],axis=1)
    def describe(p):
        v=correct(p);return dict(micro=v.mean(1).tolist(),macro=(v@draw[0]).tolist(),
           perColor={q['design']['colors'][i]:v[:,labels==i].mean(1).tolist() for i in np.unique(labels)})
    stats={k:describe(a) for k,a in controls.items()};stats['native']=describe(ref);stats['full']=describe(full)
    cases=[];table=[];anchors={};records={};bounds=[0,8,14,19,23,25,27,28,30,32,34,35,36,37,38,39,40]
    for l in range(41):
        quota(COL)
        for site,x in zip(['name','part','end'],field14(l)):
            a=x[:,:,0]
            z=lens(a);lensTop=best14(z)
            if site=='end' and l==40:
                anchors=dict(max=float(abs(z-raw[...,:11]).max()),agree=float((lensTop==ref).mean()))
                need(anchors['max']<=.15 and anchors['agree']>=.995,'lens anchor '+str(anchors))
            # Unvarying inputs have no identity information; use prior.
            fitted=prior if l==0 and site!='name' else best14(probe14(a,y,f))
            for method,p in [('lens',lensTop),('probe',fitted)]:
                tag=site+'_'+str(l)+'_'+method
                v=correct(p);pred=(p==ref).mean((1,2,3))
                gain=draw@(v[:,None]-ctr).reshape(9,85).T;lower=np.quantile(gain[1:],.025,axis=0)
                good=bool((pred.min()>=.80 and gain[0,::3].min()>=.10 and lower[::3].min()>0) if method=='lens' else
                     (gain[0].min()>=.05 and lower.min()>0))
                records[tag]=dict(**describe(p),agree=pred.tolist(),gain=gain[0].reshape(3,3).tolist(),
                             low=lower.reshape(3,3).tolist(),passed=good)
                for j,fr in enumerate(FS):
                    table.append(dict(layer=l,site=site,method=method,frame=fr,micro=float(v[j].mean()),macro=float(draw[0]@v[j]),
                        agreement=pred[j],gainPrior=gain[0,3*j],gainSpell=gain[0,3*j+1],gainEmbed=gain[0,3*j+2],allFrames=good))
                if l in bounds:
                    for i in range(85):
                        cases.append(dict(case=tag+'_'+str(i),family=f[i],reference=int(labels[i]),answers=' '.join(map(str,p[:,i].ravel()))))
        if l%4==0:log('hs'+str(l),l+1,41)
    spans={}
    for site in ['name','part','end']:
        for method in ['lens','probe']:
            spans[site+'_'+method]=[l for l in range(39) if all(records[site+'_'+str(j)+'_'+method]['passed'] for j in range(l,l+3))]
    return dict(shard=shard,anchors=anchors,baselines=stats,records=records,spans=spans,counts=cnt.tolist()),cases,table
if __name__=='__main__':stage14(COL,read14,SPECC)
