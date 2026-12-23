"""Compare product forecasts, interventions and final answers separately."""
from p4553_base import *
from p4553_signal import sets53,reads
from p4553_edge import KEYS,PRED,select53
from p4552_measure import readout,harmonize
def run(d,store):
    docs=read(D/'natural/local/inputs.json');sel=read(D/'edge/local/sample.json');n=len(sel)
    require(sel==select53(docs['test']),'items')
    items=[docs['test'][i]for i in sel]
    sets=[a for a in sets53(items)if a[0]['group']in ['all','changedSame','changedDiff','plain','cueLength','new']]
    z=np.load(D/'edge/local/field.npz')
    common=['C'if k=='cut'else k for k in KEYS]
    rows,counts,cases,raw=readout(common,sets,items,z['score'],z['fp'],z['qk'])
    for entry in rows+counts+cases:
        for k in ['arm','control']:
            if entry.get(k)=='C':entry[k]='cut'
    q,slot,mass=reads(z['qk'],n);paired=[];edges=[];forecasts=[];positions=[]
    truth=raw['gold'];correct=raw['colorTop']==truth[:,None,None,:,None]
    comps=[('jac',k)for k in ['cut','flat','near','fixed','amplitude','oracle']]+[('local','jac'),('ref','cut'),('list','both'),('cut','both'),('ctrlNeutral','neutral')]
    for tag,m,agg in sets:
        for r in range(2):
            for name,x in [('color',raw['color']),('fp',raw['fp']),('D',raw['D'][...,0:1])]:
                e=sq(x[m,r]-x[m,r,:1]);base=e[:,1]
                for a,b in comps:
                    diff=e[:,KEYS.index(b)]-e[:,KEYS.index(a)]
                    entry=dict(**tag,read=name,reg=r,a=a,b=b)
                    paired.append(add(entry,agg,dict(win=score49(diff)),dict(gap=(diff,base))))
            for j,k in enumerate(KEYS):
                hit=correct[m,r,:,:,j]
                entry=dict(**tag,reg=r,arm=k)
                val=q[m,r,j,0];c0=q[m,r,0,0]
                edges.append(summary49(entry,agg,dict(D=val,delta=val-c0,pair=score49(val),shift=score49(val)-score49(c0),slot=score49(slot[m,r,:,:,j,0]).mean((1,2)),
                    hit=hit.mean((1,2)),versusF=hit.mean((1,2))-correct[m,r,:,:,0].mean((1,2)),mass=mass[m,r,j,0])))
    for l in range(2):
        get=lambda s:z[s+str(l)]
        idx=get('idx');col=get('coord');pred=get('score').astype(float)
        den=get('den').astype(float);tot=get('total').astype(float);top=get('unit');oracle=get('oracle')
        err=get('selectEnergy').astype(float);truth=get('truth').astype(float)
        require(np.max(abs(truth**2*get('down')[top]-err)/(1+err))<2.e-6,'energy')
        require(np.allclose(err.sum(1),pred[:,0,5],rtol=2.e-5),'selected')
        require(np.allclose(pred[:,5,4],256),'oracle')
        require(np.array_equal(idx,z['idx0'])and np.array_equal(col,z['coord0']),'rows')
        for r in range(2):
            for part in ['whole','multi','end']:
                active=(col[:,0]//4==r)
                if part=='multi':active&=col[:,1]-col[:,2]>=2
                if part=='end':active&=col[:,1]==col[:,3]
                w=np.bincount(idx[active],minlength=n)
                def pool(x):return np.bincount(idx[active],x[active],minlength=n)/np.maximum(1,w)
                by=np.stack([pool(x)for x in den.T],1)
                all0=pool(tot)
                take=np.stack([pool(pred[:,k,5])for k in range(len(PRED))],1)
                for tag,m,agg in sets[:4]:
                    if not np.all(w[m]>0):
                        # Whole-pair eligibility is explicit for the two-or-more previous pieces diagnostic.
                        m=m&(w>0);members=[items[i]for i in np.flatnonzero(m)]
                        agg=group49(members);tag=dict(group=tag['group'],**meta49(members))
                    for k,name in enumerate(PRED):
                        t=dict(**tag,block=l,reg=r,scope=part,method=name,positions=int(w[m].sum()))
                        b=all0[m];ex=take[m,k]
                        ratio=dict(energy=(ex,b),vsFlat=(ex-take[m,1],b),vsNear=(ex-take[m,2],b),vsFixed=(ex-take[m,3],b),
                                   vsAmp=(ex-take[m,4],b),vsOracle=(ex-take[m,5],b))
                        if k<3:
                            for c,lab in enumerate(['residual','gate','up','product']):
                                base=by[m,c];ratio[lab]=(base-pool(pred[:,k,c])[m],base)
                        forecasts.append(add(t,agg,dict(hit=pool(pred[:,k,4]/256)[m]),ratio))
        mv,sv,av,samplePre=[get(name)for name in ["m","source","alpha","pred"]]
        for i in range(len(col)):
            a,j,b,e=col[i]
            if j!=e or a%4>1:continue
            p=sel[idx[i]];v=docs['pairs'][8*p+a]
            positions.append(dict(pair=p,block=l,row=a,pos=j,token=v['ids'][j],mass=mv[i].tolist(),at=sv[i].tolist(),peak=av[i].tolist(),
                unit=top[i,:5].tolist(),pred=samplePre[i,:5].tolist(),truth=truth[i,:5].tolist(),hits=int(pred[i,0,4])))
        print('layer',l,len(idx),flush=True)
    for v in cases:v.update(original=sel[v['i']])
    for k,v in [('effects',harmonize(rows)),('counts',counts),('cases',cases),('comparison',paired),('read',edges),('forecast',harmonize(forecasts)),('position',positions)]:
        check41(d,k+'.csv',v,store)
    pack(d,'effects.npz',raw,store)
if __name__=='__main__':
    spec=dict(SPEC53,analysis='Selected early target-head cut is the sole denominator in G. neutral odds saved before local replacement, interpret only final score there. 256 selected products before down. Forecast weights per pair average positions then equal genus. multi=at least 2 earlier pieces. Energy and hit rates vs cut and alternate. Omit Jacobian scores for baselines without dense prediction.')
    calc(protocol('measure',spec,['natural','signal','edge','measure'],['material','natural','edge']),run)
