"""Paired effects relative to W-F. A separate column for the paired deletion, never conflate with inhibition of transfer."""
from p4542_causal import *
LABELS=ARMS+['zeroContrast','nullContrast','sumKV','sumPosition','sumSkip','sumHeads','sumMLP']
def scores(x):
    d=x-x[:,:1]
    T=d[:,1]
    extra=[x[:,a]-x[:,b] for a,b in [(17,16),(19,18)]]
    extra+=[d[:,a]+d[:,b] for a,b in [(2,3),(4,5),(6,7),(8,9),(21,22)]]
    v=np.concatenate([d,np.stack(extra,1)],1)
    return np.stack([sq(v-T[:,None]),dot(v,T[:,None]),sq(v)],-1)
def run(d,write):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta'];root=D/'causal/local'
    z=np.load(root/'causal.npz');nat=z['native'];g=m['gold'][ix];a0=np.arange(len(ix))
    require(np.array_equal(ix,z['ix'])and np.array_equal(raw,z['raw']),'inventory')
    a=np.load(root/'hs12.npy',mmap_mode='r')
    require(np.array_equal(a[:,0],oldstates(ids,12)),'hs12 baseline')
    count=np.cumsum(diff,axis=1)
    visible=((count>0)&same).sum(1)>0
    require(np.array_equal(a[~visible,5],a[~visible,0]) and np.array_equal(a[~visible,4],a[~visible,1]),'causal impossibility')
    norm=np.sqrt(z['norms'][:,:-4].astype(float))
    ratio=norm[:,:,1]/norm[:,:,0]
    require(np.isfinite(ratio).all()and np.max(np.abs(ratio-1))<.05,'dose')
    L={k:center(z[k][...,:11].astype(float))for k in ['native','read']}
    effects={k:scores(v) for k,v in L.items()}
    for l in HEAD:effects['V'+str(l)]=scores(unpack(z['V'+str(l)]))
    effects['hs12']=np.concatenate([scores(unpack(b)) for b in np.array_split(a,75)])
    results=[];checks=[];examples=[];pairs=[];compare=[]
    for reg in [1,0]:
        for order in [0,1]:
            for pool,flag in [('primary',raw//8<413),('same',raw//8>=413),('primaryVisible',(raw//8<413)&visible)]:
                ab=np.flatnonzero((a0<2996)&flag&(m['register'][ix]==reg)&(m['order'][ix]==order)).reshape(-1,2)
                A,B=ab.T;require(np.array_equal(A^1,B),'directions')
                f=m['family'][ix[A]];ge=m['genus'][ix[A]]
                if pool=='primaryVisible'and len(set(f))<10:continue
                agg=group(f,ge)
                base=dict(reg=reg,order=order,pool=pool,n=len(A),families=len(set(f)),genera=len(set(ge)),visible=int(visible[A].sum()))
                for mode,measure in effects.items():
                    errs,projs,power=measure[ab].mean(1).transpose(2,1,0)
                    e=errs[0]
                    for i,tag in enumerate(LABELS):
                        row=dict(**base,mode=mode,arm=tag)
                        ratios(row,agg,R=(e-errs[i],e),signed=(projs[i],e),energy=(power[i],e))
                        results.append(row)
                    for c,alt in [(8,10),(8,12),(8,20),(9,23),(24,25),(7,6),(3,2),(4,5),(21,22)]:
                        row=dict(**base,mode=mode,first=LABELS[c],second=LABELS[alt])
                        ratios(row,agg,gain=(errs[alt]-errs[c],e))
                        compare.append(row)
                for mode,sc in L.items():
                    decision=win(sc);sel=decision[ab]
                    start=sel[:,:,0];both=(start==g[ab]).all(1);goal=sel[:,:,1]
                    correct=start==g[ab];changed=start!=goal
                    for i,tag in enumerate(ARMS):
                        endchoice=sel[:,:,i]
                        checks.append(dict(**base,mode=mode,arm=tag,
                            targetChanges=int(changed.sum()),matchChange=int((changed&(endchoice==goal)).sum()),
                            extra=int((~changed&(endchoice!=start)).sum()),changes=int((endchoice!=start).sum()),
                            right=int(correct.sum()),lost=int((correct&(endchoice!=start)).sum()),ties=int((endchoice<0).sum()),
                            both=int(both.sum()),lostPair=int((both&(endchoice!=start).any(1)).sum()),
                            reversed=int((both&(endchoice==g[ab[:,::-1]]).all(1)).sum())if pool=='primary'else ''))
                    if mode=='native'and pool!='primaryVisible':
                        for k,(b,c)in enumerate(ab):
                            pairs.append(dict(**base,A=ids[b],B=ids[c],different=int(diff[b].sum()),context=bool(visible[b]),rightA=g[b],rightB=g[c],
                                **{label+str(h):sel[k,h,i]for h in range(2)for i,label in enumerate(ARMS)}))
    for ai in np.flatnonzero((ids==1010)&(ids[a0^1]==4458)):
        for n in [ai,ai^1,ai^2,ai^3]:
            for i,arm in enumerate(ARMS):
                y=nat[n,i]
                examples.append(dict(qid=ids[n],name=m['name'][ix[n]],order=m['order'][ix[n]],gold=g[n],arm=arm,
                    top=win(y[:11]),margin=float(y[9]-y[4]),white=float(y[9]),green=float(y[4]),actual=int(y[11])if y[13]>y[14]else -1))
    require(len(examples)==96 and len(pairs)==1498,'coverage')
    for k,v in [('effects',results),('decisions',checks),('examples',examples),('pairs',pairs),('vs',compare)]:
        check41(d,k+'.csv',v,write)
    print('norm ratio',ratio.min(),ratio.max(),'visible',visible[:-4].sum(),flush=True)
if __name__=='__main__':
    p=protocol('effects',dict(reference='W-F centered score effect, state and V separately',statistics=SPEC['test'],
        extra='sum=retrospective add, contrast=zero on both sides, visible=same token after first different one, exploratory. Rotate realized norm within 5%. Both directions. No tuning.'),
        ['causal','effects'],['causal'])
    calc(p,run)
