"""Single-query cross-name ranking. Score all four frame combinations and both directions jointly."""
from p4550_base import *
from p4549_material import tri
from collections import Counter
PARTS=['full','first','last','nonfinal','noFirst','idf','common']
def evaluate(v,mask):
    count=mask.sum(1)
    s=v[np.arange(len(v)),np.arange(len(v))][:,None,:]
    beat=((v>s+1.e-11)&mask[...,None]).sum(1)
    ties=((abs(v-s)<=1.e-11)&mask[...,None]).sum(1)
    return np.stack([((beat==0)/ties).mean(1),((beat==0)&(ties==1)).all(1),beat.mean(1),count],1)
def run(d,store):
    start=time.monotonic();m=cases();_,docs,pool=meta()
    ids,dev=(np.unique([r['subj']for r in m[v]['items']])for v in ['eval','dev'])
    u=pool['U'][ids];v=pool['U'][dev];g=pool['gen'][ids];f=pool['family'][ids];gold=pool['gold'][ids]
    n=len(ids);allq=np.concatenate([u.ravel(),v.ravel()])
    require(n==475 and len(dev)==180 and len(np.unique(allq))==len(allq),'unique')
    mask=g[:,None]==g
    cut=np.cumsum([0]+[z['pos'][0]-z['start']+1 for z in docs])
    tok={j:docs[j]['ids'][docs[j]['start']:docs[j]['pos'][0]+1]for j in allq}
    weights={}
    for subset in [ids,dev]:
        for gen in np.unique(pool['gen'][subset]):
            sub=pool['U'][subset[pool['gen'][subset]==gen]]
            for r in range(2):
                for t0 in range(2):
                    jj=sub[:,r,t0]
                    freq=Counter(a for j in jj for a in set(tok[j]))
                    for k in jj:
                        w=np.array([freq[z]/len(jj)for z in tok[k]])
                        weights[k]=(-np.log(w),w)
    plain=np.array([not any(tri(pool['names'][s,0])&tri(pool['names'][b,1])or tri(pool['names'][s,1])&tri(pool['names'][b,0])for b in ids[g==g[j]])for j,s in enumerate(ids)])
    cols={'all':mask,'same':mask&(gold[:,None]==gold)}
    old=np.load(SRC49/'lookup/local/items.npz')
    require(np.array_equal(ids,old['ids']),'prior')
    agg0={}
    for key,z in cols.items():
        for name,ok in [('2+',z.sum(1)>=2),('4+',z.sum(1)>=4),('clean',(z.sum(1)>=2)&plain)]:
            if ok.sum():agg0[key,name]=(ok,group(f[ok],g[ok]))
    ref={};rows=[];examples=[]
    for step,l in enumerate([0,12,20]):
        file=ROOT31/f'span{l}.npy'
        require(sha(file)==read(ROOT31/'index.json')['files'][file.name]and file.stat().st_size==128+cut[-1]*10240,'span')
        x=np.memmap(file,mode='r',offset=128,shape=(cut[-1],5120),dtype='<u2')
        for part in PARTS:
            h=np.zeros((len(docs),5120),float)
            for j in allq:
                a=unpack(x[cut[j]:cut[j+1]])
                if part=='first':a=a[:1]
                if part=='last':a=a[-1:]
                if part=='nonfinal':a=a[:max(1,len(a)-1)]
                if part=='noFirst':a=a[min(1,len(a)-1):]
                if part in ('idf','common'):
                    w=weights[j][int(part=='common')]
                    if w.sum()>0:a=a*w[:,None]
                h[j]=a.mean(0)
            h=unit(h)
            q=unit(h[u]-h[v].mean(0))
            sims=np.stack([q[:,1,i]@q[:,0,j].T for i in range(2) for j in range(2)],-1)
            for key,mat in cols.items():
                s=np.stack([evaluate(b,mat) for b in [sims,sims.transpose(1,0,2)]],1)
                if part=='full':
                    for r in range(2):require(np.array_equal(old[f'{key}_center_{l}_{r}'],s[:,r]),'prior score')
                stable=s[:,:,1].all(1)
                ref[f'{key}_{part}_{l}']=s
                prev0=ref[f'{key}_{part}_0'];full=ref[f'{key}_full_{l}']
                for (group0,name),(ok,agg)in agg0.items():
                    if group0!=key:continue
                    row=dict(group=key,scope=name,hs=l,part=part,n=int(ok.sum()),genera=len(set(g[ok])),families=len(set(f[ok])),exact=int(stable[ok].sum()),prior=int(prev0[ok,:,1].all(1).sum()))
                    vals=dict(scientific=s[:,0,0],common=s[:,1,0],both=stable,vs0=stable*1.-prev0[:,:,1].all(1),
                        vsFull=stable*1.-full[:,:,1].all(1),gain0=s[:,0,0]-prev0[:,0,0],gain1=s[:,1,0]-prev0[:,1,0],
                        full0=s[:,0,0]-full[:,0,0],full1=s[:,1,0]-full[:,1,0],chance=1/s[:,0,3])
                    rows.append(summary49(row,agg,{k:v0[ok]for k,v0 in vals.items()}))
                if key=='all'and part=='full':
                    for i0 in [295,1157]:
                        i=np.flatnonzero(ids==i0)[0]
                        examples.append(dict(hs=l,subj=i0,n=int(mask[i].sum()),name=pool['names'][i0].tolist(),scientific=s[i,0,2]+1,common=s[i,1,2]+1))
            del q,h
        sec=time.monotonic()-start
        msg=f'{now()} hs{l} {step+1}/3 elapsed_s={sec:.1f} ETA_s={sec*(2-step)/(step+1):.1f}'
        print(msg,flush=True)
        if store:
            with (d/'output.log').open('a',encoding='utf8')as fh:print(msg,file=fh)
    check41(d,'identity.csv',rows,store);check41(d,'example.csv',examples,store)
    pack(d,'items.npz',dict(**ref,ids=ids,plain=plain),store)
if __name__=='__main__':
    spec=dict(SPEC,additional='Reuse P4531 spans of 475 P4549 eval species in 69 genera and 180 separate dev. Reproduce full dev-centered lookup in both directions then stricter joint unique rank 1 all eight trials per species. First, last, before last, after first (single piece kept), within-register congeneric negative log document frequency vs frequency weighted means (transductive monolingual dictionary, no alignment used, fallback full when weights zero). Repeat same-color only as diagnostic. Clean excludes query sharing character trigrams with any opposite name in the genus. Stable increase above embedding requires lower bound >0 both directions plus joint. No causal claim for pooling.')
    calc(protocol('identity',spec,['identity'],['sample']),run)
