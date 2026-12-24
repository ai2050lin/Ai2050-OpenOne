"""Compare post-association transfer and protection. Report original and post-association baselines."""
from p4604_replay import *
import csv
def margin64(y,new):
    z=y.copy();i=np.arange(len(y))
    l=z[i,:,:,new];z[i,:,:,new]=-np.inf
    return l-np.logaddexp.reduce(z,-1)
def transfer(y):
    return ((y[:,:,4]-y[:,:,10])+(y[:,:,13]-y[:,:,15]))*.5
def results(tag):
    doc,panel=get64();sel,pairs,Z=groups64();n=len(sel);idx=np.arange(n)
    dr=valid(tag);params=jsonread(dr.parent/'offline_plan.json')['design']
    ad,first,half=preflight(*params['sources'][1:])
    for root,h in zip([ad,first,half],params['indexes']):check(root/'index.json',h)
    raw=np.load(dr/'effects.npz')
    b0=np.load(first/'scores.npy').astype(float)
    gold=np.array([v['gold']for v in pairs])
    s=raw['scores'].astype(float);z0=np.load(G/'base.npy').reshape(-1,16,11)[sel].astype(float)
    orig=rel(z0[:,None].repeat(2,axis=1))
    state=np.stack([rel(b0[:,j,None].repeat(2,axis=1))for j in [0,1,2,3,1]])
    need(abs(orig-state[0]).max()<.0005,'original')
    ref=orig.argmax(-1)
    stats={};curves=[];tops=[];ctrl=[];rows=[]
    for col in [0,1]:
        new=Z[:,col]
        measures={}
        deltas=[];results0=[];alt=[]
        for j,k in enumerate(arm):
            a=rel(s[:,j,col])
            y=margin64(a,new)-margin64(state[j],new)
            deltas.append(y);actual=a.argmax(-1);results0.append(actual)
            diff=a-state[j];gain=diff[idx,:,0,new]-diff[idx,:,0,gold]
            v=state[j].copy();v[idx,:,:,new]+=gain[:,:,None]
            alt.append(v.argmax(-1))
        curves.append(deltas);tops.append(results0);ctrl.append(alt)
        for g in [85,98]:
            f=Families(pairs,g);tgt=[];dmg=[];Jvals=[]
            res={'directions':int(f.on.sum()*2),'arms':{}}
            for j,k in enumerate(arm):
                y=deltas[j];jt=transfer(y)
                true=y[:,:,[4,13]].mean(-1);false=y[:,:,[10,15]].mean(-1)
                top=results0[j]
                def count(u):return [int(u[f.on].sum()),int(u[f.on].all(-1).sum())]
                def study(v):
                    ok=v==new[:,None,None];stable=v==ref
                    all0=ok[:,:,target].all(-1);all1=stable[:,:,protected].all(-1)
                    both=all0&all1
                    goodbase=(ref[:,:,target]==gold[:,None,None]).all((1,2))
                    return dict(teach=count(ok[:,:,0]),latin=count(ok[:,:,[0,1,12]].all(-1)),
                        alias=count(ok[:,:,[3,4,13]].all(-1)),goal=count(all0),keep=count(all1),
                        strict=count(both),clean=count(both&goodbase[:,None]),baseCount=int(goodbase[f.on].sum()),
                        perRole=[f.avg(u)for u in np.moveaxis(ok[:,:,target],-1,0)],
                        teachRate=f.avg(ok[:,:,0]),targetRate=f.avg(ok[:,:,target]),harm=f.avg(~stable[:,:,protected]),
                        leafHarm=f.avg(~stable[:,:,[2,5,8,11]]),nearHarm=f.avg(~stable[:,:,[6,7,9,10,14,15]]),
                        undamagedAfterAssociation=f.avg((v==state[j].argmax(-1))[:,:,protected]))
                o=study(top)
                o.update(J=f.test(jt),true=f.avg(true),wrong=f.avg(false),J2=f.avg(y[:,:,4]-y[:,:,10]),J3=f.avg(y[:,:,13]-y[:,:,15]),
                    bothPositive=f.avg((jt>0).all(-1)),teacherShift=f.avg(y[:,:,0]),uniform=study(alt[j]),
                    initHarm=f.avg(state[j].argmax(-1)!=ref),
                    third=f.avg((top[:,:,0]!=new[:,None])&(top[:,:,0]!=gold[:,None])),
                    preAlias=f.avg((state[j].argmax(-1)[:,:,[4,13]]==gold[:,None,None])))
                res['arms'][k]=o;Jvals.append(jt)
                tt=top[:,:,target]==new[:,None,None];bad=top[:,:,protected]!=ref[:,:,protected]
                tgt.append(tt.mean(-1));dmg.append(bad.mean(-1))
                for i in np.flatnonzero(f.on):
                    for side in (0,1):
                        names=[v['id']for v in pairs[i]['ab'][::1-2*side]]
                        rows.append([sel[i],g,pairs[i]['family'],*names,k,int(new[i]),jt[i,side],true[i,side],false[i,side],
                            int(tt[i,side].sum()),int(bad[i,side].sum()),int(tt[i,side].all() and not bad[i,side].any()),*top[i,side].tolist()])
            stats.setdefault(str(g),dict(association={},step={},colors=[]))
            r=stats[str(g)];r['colors'].append(res)
            for j in [0,2,3]:r['association'][f'{col}_{arm[j]}']=f.test(Jvals[1]-Jvals[j])
            r['step'][f'{col}_target']=f.test(tgt[4]-tgt[1])
            r['step'][f'{col}_safety']=f.test(dmg[1]-dmg[4])
    geom=raw['geometry']
    # length of the two-step sum, relative to the total path-length budget.
    ratio=np.sqrt((geom[...,0]/4+geom[...,1]+geom[...,2])/geom[...,0])
    cos=geom[...,2]/np.sqrt(geom[...,0]*geom[...,1])
    for g,r in stats.items():
        f=Families(pairs,int(g));holm(r['association']);holm(r['step'])
        r['stepGeometry']=dict(net=f.avg(ratio),cos=f.avg(cos))
        yy=np.asarray(curves)
        both=np.stack([transfer(yy[k,1])-transfer(yy[k,0]) for k in [0,1]])
        r['pairedPositive']=int((both>0).all(0)[f.on].sum())
        r['pairedBidirectional']=int((both>0).all(0).all(-1)[f.on].sum())
    need(np.isfinite(curves).all(),'scores')
    save(O/'report.json',stats)
    np.savez(O/'relative.npz',delta=curves,top=tops,uniform=ctrl,initial=state.argmax(-1))
    with (O/'edits.csv').open('w',encoding='utf8',newline='')as h:
        w=csv.writer(h);w.writerow(['oldPair','group','family','teacher','neighbor','arm','new','J','own','other','hit6','damage10','pass',*[f'role{i}'for i in range(16)]])
        w.writerows(rows)
    print('report',sha(O/'report.json'))
if __name__=='__main__':results(sys.argv[-1])
