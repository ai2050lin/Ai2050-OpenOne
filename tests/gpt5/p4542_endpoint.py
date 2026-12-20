"""Read the separately clamped upstream routes."""
from p4542_chain import *
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta'];root=D/sys.argv[1]/'local'
    z=np.load(root/'chain.npz')
    a=np.sqrt(z['dose'][:-4].astype(float))
    valid=a[:,0]>1e-6;ratio=a[valid,1]/a[valid,0]
    require(valid.all() and np.max(abs(ratio-1))<.05,'donor dose')
    print('dose range',len(ratio),ratio.min(),ratio.max())
    original=np.load(D/'blocks/local/blocks.npz')['metrics']
    change=z['traces'][:5,:,0]
    require(np.allclose(change[:,:,[0,1,2,3,4]],original[:,:,0,0,[0,1,2,3,14]],atol=1e-5,rtol=1e-4),'early replay')
    require(np.array_equal(ix,z['ix']) and np.array_equal(raw,z['raw']),'index')
    L={key:center(z[key][...,:11].astype(float))for key in ['native','read']}
    g=m['gold'][ix];a0=np.arange(len(ix))
    def summary(x):
        t=x[:,1:2]-x[:,:1];y=x-x[:,:1]
        return np.stack([sq(t-y),sq(y),dot(t,y)],-1)
    effects={k:summary(v)for k,v in L.items()}
    for l in HEAD:effects['V'+str(l)]=summary(unpack(z['V'+str(l)]))
    h=np.load(root/'hs12.npy',mmap_mode='r')
    effects['hs12']=np.concatenate([summary(unpack(a))for a in np.array_split(h,50)])
    a=z['traces'].astype(float)
    for i in range(12):
        effects['diff'+str(i)]=a[i,:,0]
        if i>0:effects['shared'+str(i)]=a[i,:,1]
    results=[];checks=[];examples=[];compare=[]
    for reg in (1,0):
        for o in (0,1):
            for pool,flag in [('primary',raw//8<413),('same',raw//8>=413)]:
                ab=np.flatnonzero((a0<2996)&flag&(m['register'][ix]==reg)&(m['order'][ix]==o)).reshape(-1,2)
                A,B=ab.T;require(np.array_equal(A^1,B),'both')
                f=m['family'][ix[A]];ge=m['genus'][ix[A]];agg=group(f,ge)
                base=dict(reg=reg,order=o,pool=pool,n=len(A),families=len(set(f)),genera=len(set(ge)))
                for mode,measure in effects.items():
                    errs,power,projs=measure[ab].mean(1).transpose(2,1,0)
                    e=errs[0]
                    if mode.startswith('shared') and len(set(f[e>0]))<8:continue
                    require((agg([e])>0).all(),'denominator '+mode)
                    for i,key in enumerate(MODES):
                        row=dict(**base,mode=mode,arm=key,nonzero=int((e>0).sum()))
                        ratios(row,agg,R=(e-errs[i],e),signed=(projs[i],e),energy=(power[i],e))
                        results.append(row)
                    for i,j in [(5,6),(5,4),(7,4),(2,4),(3,4)]:
                        row=dict(**base,mode=mode,first=MODES[i],second=MODES[j])
                        ratios(row,agg,gain=(errs[j]-errs[i],e))
                        compare.append(row)
                for mode,sc in L.items():
                    sel=win(sc)[ab];start=sel[:,:,0];correct=start==g[ab];both=correct.all(1);goal=sel[:,:,1]
                    for i,tag in enumerate(MODES):
                        y=sel[:,:,i];sw=start!=goal
                        checks.append(dict(**base,mode=mode,arm=tag,targetChanges=int(sw.sum()),matchChange=int((sw&(y==goal)).sum()),
                            extra=int((~sw&(y!=start)).sum()),changes=int((y!=start).sum()),right=int(correct.sum()),lost=int((correct&(y!=start)).sum()),
                            both=int(both.sum()),lostPair=int((both&(y!=start).any(1)).sum())))
    for ai in np.flatnonzero((ids==1010)&(ids[a0^1]==4458)):
        for n in [ai,ai^1,ai^2,ai^3]:
            for i,key in enumerate(MODES):
                y=z['native'][n,i]
                examples.append(dict(qid=ids[n],name=m['name'][ix[n]],order=m['order'][ix[n]],gold=g[n],arm=key,
                    top=win(y[:11]),margin=float(y[9]-y[4]),marginFP=float(L['read'][n,i,9]-L['read'][n,i,4])))
    require(len(examples)==32,'fixed pair')
    for key,val in [('paths',results),('vs',compare),('decisions',checks),('examples',examples)]:
        check41(d,key+'.csv',val,store)
    print([ (r['order'],r['arm'],round(r['R'],4))for r in results if r['pool']=='primary'and r['mode']=='native'and r['reg']==1])
if __name__=='__main__':
    p=protocol('endpoint',SPEC0,['chain','input','causal','endpoint'],[sys.argv[1]])
    calc(p,run)
