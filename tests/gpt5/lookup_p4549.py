"""P4549 supplemental, no paired test-time query, full congeneric dictionary in the exposed panel."""
import p4549_base
from p4549_solo import *
P='56a53d897d5a5191d38b09c008720fbe9425d7794e6869e315428b949e89151b'
def run(d,store):
    begin=time.monotonic();m=cases()
    _,docs,pool=meta();uids=np.unique([r['subj']for r in m['eval']['items']])
    dev=np.unique([r['subj']for r in m['dev']['items']])
    require(len(uids)==475 and not set(dev)&set(uids),'subject')
    ids=pool['U'][uids];other=pool['U'][dev]
    g=pool['gen'][uids];f=pool['family'][uids];gold=pool['gold'][uids]
    n=len(g)
    mask=g[:,None]==g
    eqcolor=gold[:,None]==gold
    require(mask.sum(1).min()>1,'dictionary')
    y=np.load(D/'isolated/local/single.npz')
    a=y['ids'][-726:]
    rows=[];detail=[];saved={}
    cut=np.cumsum([0]+[z['pos'][0]-z['start']+1 for z in docs])
    # Verify the original aligned 2x2 assignment by a different reduction, then remove the twin query.
    for step,l in enumerate((0,12,20)):
        file=ROOT31/f'span{l}.npy'
        require(sha(file)==read(ROOT31/'index.json')['files'][file.name] and file.stat().st_size==128+cut[-1]*10240,'span')
        x=np.memmap(file,mode='r',offset=128,shape=(cut[-1],5120),dtype='<u2')
        keep=np.unique(np.concatenate([ids.ravel(),other.ravel()]))
        emb=np.zeros((len(docs),5120),float)
        for j in keep:emb[j]=unpack(x[cut[j]:cut[j+1]]).mean(0)
        emb=unit(emb)
        for parts in np.array_split(np.arange(len(a)),10):
            delta=emb[a[parts,0]]-emb[a[parts,1]]
            v=unit(delta[:,0])@unit(delta[:,1]).transpose(0,2,1)
            require(np.max(np.abs(v-y['mean'+str(l)][-726:][parts]))<1.e-10,'cross matrix')
        for r in range(2):
            # r is the language of the dictionary, as in the two-name task.
            base=emb[ids[:,r]]
            query=emb[ids[:,1-r]]
            for mode in ['raw','center']:
                ref=base if mode=='raw'else unit(base-emb[other[:,r]].mean(0))
                cue=query if mode=='raw'else unit(query-emb[other[:,1-r]].mean(0))
                sim=np.stack([cue[:,i]@ref[:,j].T for i in range(2) for j in range(2)],-1)
                selfscore=sim[np.arange(n),np.arange(n)][:,None,:]
                for same,groupmask in [('all',mask),('same',mask&eqcolor)]:
                    group0=groupmask.sum(1);eligible=group0>=2
                    rank=((sim>selfscore+1.e-11)&groupmask[...,None]).sum(1)
                    count=((abs(sim-selfscore)<=1.e-11)&groupmask[...,None]).sum(1)
                    hit=(rank==0)/count
                    strict=((rank==0)&(count==1)).all(1)
                    p=hit.mean(1);key=f'{same}_{mode}_{l}_{r}'
                    saved[key]=np.stack([p,strict.astype(float),rank.mean(1),group0],1)
                    for minimum in (2,4):
                        ok=group0>=minimum
                        agg=group(f[ok],g[ok])
                        ctrl=1/group0[ok];score=p[ok]
                        row=dict(name=same,mode=mode,minimum=minimum,hs=l,reg=r,n=int(ok.sum()),families=len(set(f[ok])),genera=len(set(g[ok])),largest=int(max(group0[ok])),exact=int(strict[ok].sum()))
                        baseline=saved[f'{same}_{mode}_0_{r}'][ok,0]
                        rows.append(summary49(row,agg,dict(top=score,vsEmbedding=score-baseline,chance=ctrl,lift=score-ctrl,strict=strict[ok],opposite=hit[ok,1:3].mean(1))))
                if mode=='center':
                    for h in [295,1157]:
                        j=int(np.flatnonzero(uids==h)[0])
                        idx=np.flatnonzero(mask[j])
                        winner=idx[np.argmax(sim[j,idx,:],axis=0)]
                        detail.append(dict(subject=h,hs=l,reg=r,n=len(idx),ranks=(1+(sim[j,idx,:]>sim[j,j,:]+1.e-11).sum(0)).tolist(),winners=uids[winner].tolist(),winnerNames=pool['names'][uids[winner],r].tolist()))
        elapsed=time.monotonic()-begin
        msg=f'{now()} hs{l} {step+1}/3 elapsed_s={elapsed:.1f} ETA_s={elapsed*(2-step)/(step+1):.1f}'
        print(msg,flush=True)
        if store:
            with (d/'output.log').open('a',encoding='utf8')as fh:print(msg,file=fh)
    check41(d,'lookup.csv',rows,store);check41(d,'example.csv',detail,store)
    pack(d,'items.npz',dict(**saved,ids=uids),store)
if __name__=='__main__':
    require(sha(D/'final.json')==P,'main')
    spec=dict(main=P,posthoc=True,scope='All 475 exposed subjects. CPU supplemental after successful paired whole-name tests. Query one name only against all same-genus opposite-register names, and a same-color dictionary as diagnostic only. 2+ and 4+ species. Compare whole-name hs0,12,20 each order pair averaged, raw cosine and dev centered (180 subjects separate register and order means on unit vectors, renormalize). Tied maxima receive reciprocal credit, strict all four template comparisons require unique top. Equal genus, family bootstrap 4000. No selection by labels in main. Old states only. No weight changes or model calls. Exploratory, <120s.')
    p=protocol('lookup',spec,['rank','solo','material'],['roster','isolated'])
    p['code']['lookup_p4549.py']=sha(HERE/'lookup_p4549.py')
    calc(p,run)
