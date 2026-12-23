"""Separate attention routes to the answer with two-by-two cuts. Scores and adverse effects."""
from p4550_base import *
from p4550_native import ARMS
from p4550_attention import groups
def run(d,store):
    p=panel();items=p['items'];n=len(items);design=read(D/'native/offline_plan.json')
    require(design['design']['arms']==ARMS,'arms')
    data=np.load(D/'native/local/field.npz')
    a=np.array([v['pair']for v in items]);known=np.array([v['ok']for v in items]).all(1)
    prev=np.load(SRC49/'test/local/field.npz')['score'].reshape(-1,8,15)
    orig=data['nameS'][:,0].reshape(n,8,15)
    require(np.array_equal(orig[a>=0,:,:11],prev[a[a>=0],:,:11]),'prior scores')
    print('prior replay',np.sum(a>=0)*8,'max drift',np.max(np.abs(orig[a>=0]-prev[a[a>=0]])))
    raw={};gold=np.asarray([e['gold']for e in items]);records=[];extras=[];ex=[];tests={}
    for style in ['alone','name','ordinal']:
        h=data[style+'H'].reshape(n,2,2,2,-1,5120)
        arms=ARMS[style]
        if style=='alone':
            tests['alone_noOrder']=bool(np.array_equal(h[:,:,0],h[:,:,1]))
            continue
        tests[style+'_blocked']=bool(np.array_equal(h[:,:,:,0,arms.index('cueOff')],h[:,:,:,1,arms.index('cueOff')]))
        x=h[...,arms.index('00'),:]
        tests[style+'_noList']=bool(np.array_equal(x[:,:,0],x[:,:,1]if style=='name'else x[:,:,1,::-1]))
        if style=='name':tests['swap_other']=bool(np.array_equal(h[...,arms.index('allSwap'),:],h[:,:,:,::-1,0,:]))
    print(tests)
    require(all(tests.values()),'structural controls')
    for style in ['name','ordinal']:
        arms=ARMS[style]+(['alone']if style=='name'else [])
        def load0(z):
            v=data[style+z]
            if style=='name':v=np.concatenate([v,data['alone'+z]],1)
            return v.reshape(n,2,2,2,len(arms),-1)
        orig=load0('S');raw[style+'score']=orig
        full=np.full(orig.shape[:-1],-1)
        for k,choice in enumerate(design['choices']):full[np.isin(orig[...,11],choice)&(orig[...,13]>orig[...,14])]=k
        for mode,Y in [('native',orig[...,:11]),('fpRead',load0('R'))]:
            y=center(Y.astype(float));label=classify(y)
            ok=label==gold[:,None,None,:,None]
            fullok=full==gold[:,None,None,:,None]
            u=(y[:,:,:,0]-y[:,:,:,1])
            v=u.mean(2)
            def cal(x):return x[:,:,arms.index('F')]-x[:,:,arms.index('10')]-x[:,:,arms.index('01')]+x[:,:,arms.index('00')]
            v=np.concatenate([v,cal(v)[:,:,None,:]],2)
            raw[style+mode]=v
            for row,mask,agg in groups(items,True):
                for r in [0,1]:
                    idx=np.flatnonzero(mask);m=len(idx);a=ok[mask,r];ref=gold[mask]
                    g=v[mask,r];f=g[:,0];energy=sq(f);margin=(g[np.arange(m),:,ref[:,0]]-g[np.arange(m),:,ref[:,1]])*.5
                    get=lambda k:g[:,arms.index(k)]
                    for j,key in enumerate(arms+['interaction']):
                        b=g[:,j];gap=f-b;native=j<len(arms)
                        aimed=known[mask,1-r if style=='name'else r]
                        tag=dict(**row,style=style,mode=mode,reg=r,arm=key)
                        flags={};stats=dict(margin=margin[:,j],drop=margin[:,0]-margin[:,j],energy=energy)
                        if native:
                            success=a[:,:,:,j]
                            flags=dict(correct=int(success.sum()),complete=int(success.all((1,2)).sum()),
                              all8=int(ok[mask,:,:,:,j].all((1,2,3)).sum()),eligible=int(aimed.sum()),eligible4=int(success[aimed].all((1,2)).sum()),
                              fullTop=int(fullok[mask,r,:,:,j].sum())if mode=='native'else None,
                              lost=int((a[...,0]&~success).sum()),flips=int((label[mask,r,:,:,j]!=label[mask,r,:,:,0]).sum()))
                            stats.update(rate=success.mean((1,2)),position=sq(u[mask,r,:,j]-b[:,None]).mean(1))
                        else:
                            flags=dict.fromkeys(['correct','complete','all8','eligible','eligible4','fullTop','lost','flips'],None)
                            stats.update(rate=np.zeros(m),position=np.zeros(m))
                        values=dict(R=(energy-sq(gap),energy),retained=(dot(b,f),energy),size=(sq(b),energy),reverse=(energy-sq(f+b),energy),
                            rel00=(sq(f-get('00'))-sq(gap),energy),overControl=(sq(gap)-sq(f-get('control'if style=='name'else 'header')),energy))
                        entry=dict(**tag,**flags)
                        if row['group']in ['assay','extra']:
                            entry.update({k:float(w.mean())for k,w in stats.items()})
                            entry.update({k:float(p0.sum()/q0.sum())if q0.sum()>0 else None for k,(p0,q0)in values.items()})
                            extras.append(entry)
                        else:
                            summary49(entry,agg,stats)
                            ratios(entry,agg,**values)
                            records.append(entry)
                        if not native:
                            for k in list(entry):
                                if k.startswith(('position','rate')):entry[k]=None
            if mode=='native':
                for i,row in enumerate(items):
                    for r in range(2):
                        for j,key in enumerate(arms):
                            ex.append(dict(index=i,pair=row['pair'],group=row['group'],reg=r,arm=key,style=style,
                                gold=gold[i].tolist(),top=label[i,r,:,:,j].tolist(),all4=bool(ok[i,r,:,:,j].all()),
                                deltaNorm=float(np.linalg.norm(v[i,r,j])),first=float(v[i,r,j,gold[i,0]]),second=float(v[i,r,j,gold[i,1]])))
    for tab,rows in [('routes',records),('enriched',extras),('pairs',ex)]:check41(d,tab+'.csv',rows,store)
    pack(d,'deltas.npz',raw,store)
if __name__=='__main__':
    spec=dict(SPEC,measurement='Compute centered group logits for 11 colors, average target A minus B contrasts over both list orders BEFORE energy. R=1-SSE/energy, retained=projection, reverse=1-SSE to opposite/energy, position=variance across orders. 11-10-01+00 interaction row no discrete outcomes. Restores compared to 00 and intraname pre-cue count control. Same-color margin structurally zero. Ordinal and named contrasts scored separately. Eligible both templates in cue language for name or list language for ordinal. Full vocabulary top 1 only for native. Separate enriched flags raw descriptive. Controls require exact state equality.')
    calc(protocol('color',spec,['native','attention','color'],['native','sample']),run)
