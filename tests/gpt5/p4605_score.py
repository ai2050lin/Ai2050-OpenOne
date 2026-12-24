"""Metrics of simultaneous shared edits, with original and post-association baselines."""
import csv
from p4605_learn import *
def margin5(a,z):
    y=a.copy().astype(float);i=np.arange(len(z));new=y[i,...,z];y[i,...,z]=-np.inf
    return new-np.logaddexp.reduce(y,-1)
def analyse(re):
    dr=ok5(re);plan=jsonread(dr.parent/'offline_plan.json')['design']
    sd,ld=[U[k]/'local' for k in plan['tags']]
    for a,b0 in zip([sd,ld],plan['refs']):check(a/'index.json',b0)
    raw=np.load(dr/'scores.npz')
    sel,pairs,z,ix,tr,far=ids5();gold=np.array([u['gold']for u in pairs])
    hist=jsonread(ld/'history.json');points=np.load(ld/'stats.npz')
    def paired(a):return rel(np.repeat(a[:32,None],2,axis=1)).astype(float)
    orig=paired(raw['none0']);ref=orig.argmax(-1)
    good=(ref[:,:,target]==gold[:,None,None]).all((-1,-2))
    init=[paired(raw[k+'0'])for k in ['right','wrong','none']]
    def metrics(top,sub):
        ok=top==z[:,None,None];same=top==ref
        goal=ok[:,:,target].all(-1);keep=same[:,:,protected].all(-1)
        both=goal&keep
        def avg(a):return float(a[sub].mean())
        def count(v):return [int(v[sub].sum()),int(v[sub].all(1).sum())]
        return dict(n=int(sub.sum()),cleanN=int((good&sub).sum()),teacher=avg(ok[:,:,0]),target=avg(ok[:,:,target]),
          latin=avg(ok[:,:,[0,1,12]]),alias=avg(ok[:,:,[3,4,13]]),aliasHold=avg(ok[:,:,[4,13]]),
          damage=avg(~same[:,:,protected]),leaf=avg(~same[:,:,[2,5,8,11]]),near=avg(~same[:,:,[6,7,9,10,14,15]]),
          teachAll=count(ok[:,:,0]),goal=count(goal),keep=count(keep),strict=count(both),clean=count(both&good[:,None]),
          wrongColor=avg((~ok[:,:,target])&(top[:,:,target]!=gold[:,None,None])),
          perRole=[avg(ok[:,:,k]) for k in target])
    subgroups=dict(all=sel>=0,main=sel<82,other=sel>=82,blue=z==1,purple=z==7)
    stats={};trail={};rows=[];flat={};tops=[]
    for k,n in methods:
        label=k+str(n)
        init0=init[pos(k)]
        pred=rel(np.stack([raw[name(k,n,j)][:32]for j in range(2)],1)).astype(float)
        sc=margin5(pred,z)-margin5(init0,z)
        top=pred.argmax(-1)
        a=np.arange(32)
        own=sc[:,:,[4,13]].mean(-1);other=sc[:,:,[10,15]].mean(-1)
        gap=own-other
        # Uniform control within each pair, applied equally to every question of both species.
        gain=(pred-init0)[a,:,0,z]-(pred-init0)[a,:,0,gold]
        alt=init0.copy();alt[a,:,:,z]+=gain[:,:,None]
        tops.append(top)
        stats[label]={}
        for group,sub in subgroups.items():
            o=metrics(top,sub)
            o.update(own=float(own[sub].mean()),other=float(other[sub].mean()),J=float(gap[sub].mean()),
                initial=float((init0.argmax(-1)[sub]!=ref[sub]).mean()),uniform=metrics(alt.argmax(-1),sub))
            stats[label][group]=o
        for i,pair in enumerate(pairs):
            for j in range(2):
                hit=int((top[i,j,target]==z[i]).sum())
                bad=int((top[i,j,protected]!=ref[i,j,protected]).sum())
                rows.append([sel[i],pair['family'],pair['ab'][j]['id'],pair['ab'][1-j]['id'],label,z[i],hit,bad,int(hit==6 and not bad),own[i,j],other[i,j],gap[i,j],*top[i,j]])
        flat[label]=sc
        for j in range(2):
            key=name(k,n,j);curve=[]
            h=hist[key]
            T=np.arange(32)*6+3*j;B=np.arange(32)*6+3*(1-j)
            prot=np.r_[B,B+1,np.arange(32)*6+2,np.arange(32)*6+5]
            ss=[points['s'+str(it)+'_'+str(v['slot'])]for it,v in enumerate(h)]
            ss.append(raw[key][:32,tp].reshape(N,11))
            for it,v in enumerate(h):
                f0=margin5(ss[it],np.repeat(z,6))
                f1=margin5(ss[it+1],np.repeat(z,6))
                delta=f1-f0
                K=points['K'+str(it)+'_'+str(v['slot'])]
                forecast=K@points[key+'_'+str(it)]
                rms=lambda x:float(np.sqrt((x**2).mean()))
                curve.append(dict(net=v['net']/v['budget'],mean=float(delta[T].mean()),pred=float(forecast[T].mean()),
                      targetRMS=rms(delta[T]),targetError=rms(delta[T]-forecast[T]),damageRMS=rms(delta[prot]),predDamage=rms(forecast[prot]),
                      teacherHits=int((ss[it+1].argmax(-1)[T]==z).sum())))
            trail[key]=curve
        o=stats[label]['all']
        print(label,*(round(o[v],4)for v in ('teacher','target','aliasHold','damage','J')),o['goal'],o['keep'],o['strict'])
    far0=np.load(G/'base.npy')[far].reshape(-1,16,11).argmax(-1)
    first=raw['right0'][32:].argmax(-1)
    last=np.stack([raw[name('joint',8,j)][32:]for j in range(2)]).argmax(-1)
    external=dict(first=float((first!=far0).mean()),both=float((last!=far0).mean()),edit=float((last!=first).mean()),
                 byRole=(last!=far0).mean((0,1)).tolist(),damage=int((last!=far0).sum()),n=int(last.size))
    print('far',external)
    save(U/'report.json',stats);save(U/'trail.json',trail);save(U/'far.json',external)
    np.savez(U/'relative.npz',**flat)
    with (U/'edits.csv').open('w',encoding='utf8',newline='')as h:
        out=csv.writer(h);out.writerow(['id','family','teach','neighbor','method','color','hit6','damage10','success','own','other','gap']+[f'role{k}'for k in range(16)])
        out.writerows(rows)
if __name__=='__main__':analyse(sys.argv[1])
