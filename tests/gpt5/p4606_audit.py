"""Cross-check decisions and counters from pre-step arrays and absolute output ordering."""
from p4606_eval import *
import csv

def audit(tag):
    d=ok6(tag);p=jsonread(d.parent/'offline_plan.json')['design']
    ld=ok6(p['train']);sd=ok6(p['seed'])
    check(ld/'index.json',p['ti']);check(sd/'index.json',p['si'])
    check(V6/'learn.md',jsonread(ld.parent/'offline_plan.json')['design']['rule'])
    hist=jsonread(ld/'progress.json');pts=np.load(ld/'points.npz')
    ck=jsonread(d/'check.json');raw=np.load(d/'scores.npz')
    sel,pairs,z,ix,_,far=ids5();_,hue,bd=design6()
    summary=jsonread(V6/'summary.json')
    ref=np.load(G/'base.npy')[ix].reshape(32,16,11).argmax(-1)
    pre=np.load(sd/'scores.npy')
    err=[];norm=[];ntrial=0;units=[]
    def f(s):
        t0=np.exp(s.astype(float)-s.max(-1,keepdims=True))
        return np.concatenate([np.log(t0[np.arange(192),c]/np.where(np.arange(11)==c[:,None],0,t0).sum(-1)) for c in (hue,8-hue)])
    for key,h in hist.items():
        j=int(key[-1]);k=key[:-1];fixed=k.startswith('fixed')
        q0=np.arange(32)*6+3*j
        safe=np.setdiff1d(np.arange(192),np.r_[q0,q0+1])
        path=0.;r=bd[j]/4;last=pre
        for it,v in enumerate(h['visits']):
            def get(a):return pts[f'{it}_{key}_{a}']
            s,H,a=get('s'),get('H'),get('alpha')
            assert np.array_equal(s,last) and np.isfinite(H).all()
            mask=np.ones(32,dtype=bool) if k not in ('XY','YX')else (np.arange(32)%4<2)==(k[it//2]=='X')
            w=np.where(np.arange(11)==z[:,None],-np.inf,s[q0])
            active=q0[mask&(s[q0,z]-w.max(-1)<.25)]
            assert v['active']==active.tolist() and not np.any(a[np.r_[q0+1,q0+193,q0+192]])
            units.append(abs(float(a@H@a)-float(len(active)>0)))
            opt=-1;end=s
            assert len(v['trials'])==((1 if fixed else 2)if len(active)else 0)
            for t1,u in enumerate(v['trials']):
                ntrial+=1
                x=get('trial'+str(t1));step=u['length']
                assert abs(step-r*(.4 if t1 else 1))<1e-8
                delta=f(x)-f(pre);a0=delta[np.r_[safe,safe+192]]
                rms=float(np.mean(a0*a0)**.5);peak=float(abs(a0).max())
                bad=int(np.count_nonzero(x[safe].argmax(-1)!=pre[safe].argmax(-1)))
                ratio=(f(x)-f(s))[active].mean()/((H@a)[active].mean()*step)
                err.extend(abs(np.array([rms,peak,bad,ratio])-[u['drift'],u['peak'],u['harm'],u['ratio']]))
                if opt==-1 and (fixed or (rms<=.65 and peak<=3 and bad<=4 and ratio>=.25)):
                    opt=t1;end=x
                    if not fixed:grow=.5<=ratio<=1.5 and rms<=.35 and peak<=1.5
            assert opt==v['choice'] and np.array_equal(end,get('end'))
            last=end
            if opt>=0:
                move=v['trials'][opt]['length'];path+=move
                if not fixed:r=min(bd[j]/4,move*(1.4 if grow else 1))
            elif v['trials']:r/=2
        assert abs(path-h['path'])<.001 and path<=bd[j]*1.001
    assert max(err)<1e-6 and max(units)<.001
    for k,j in labels6():
        key=k+str(j);mid=k.endswith('_mid');scale=1.
        if k=='scaled':scale=hist['adapt2'+str(j)]['path']/hist['fixed2'+str(j)]['path']
        moves=hist[('fixed2' if k=='scaled'else k.split('_')[0])+str(j)]['accepted']
        net=([0.]+[q['net']for q in moves if q['it']<(2 if mid else 4)])[-1]
        norm.append(abs(ck['norm'][key]-net*scale)/max(net*scale,1e-6))
    assert max(norm)<.001
    rows=list(csv.DictReader((V6/'edits.csv').open(encoding='utf8')))
    assert len(rows)==576
    for m,(k,_) in enumerate(labels6()[::2]):
        out=np.zeros((32,2,3),int)
        for j in (0,1):
            y=raw[k+str(j)][:512].reshape(32,16,11).argmax(-1)
            tar=[6*j+u for u in [0,1,3,4]]+[12+2*j,13+2*j]
            keep=np.setdiff1d(np.arange(16),tar)
            for i,pair in enumerate(pairs):
                row=rows[m*64+2*i+j]
                assert int(row['pair'])==sel[i] and row['arm']==k and row['teach']==pair['ab'][j]['id'] and int(row['new'])==z[i]
                hits=int((y[i,tar]==z[i]).sum());bad=int((y[i,keep]!=ref[i,keep]).sum())
                out[i,j]=hits,bad,int(hits==6 and bad==0)
                assert out[i,j].tolist()==[int(row[q])for q in ('hit','damage','pass')]
        v=summary[k]['all']
        assert out.sum((0,1)).tolist()==[v['hits'],v['bad'],v['strict'][0]] and int(out[:,:,2].all(1).sum())==v['strict'][1]
    report=dict(rows=len(rows),visits=len(units),trials=ntrial,decisionMax=float(max(err)),unitMax=max(units),normRelativeMax=max(norm),stage=tag)
    save(V6/'audit.json',report);print(report)
def final6():
    for stage in ['seed1','train1','eval1']:ok6(stage)
    files=list(Path(__file__).parent.glob('p4606_*.py'))+[x for x in V6.rglob('*')if x.is_file() and x!=V6/'final.json']
    dig={x.relative_to(ROOT).as_posix():sha(x)for x in sorted(files)}
    save(V6/'final.json',dict(phase=4606,source=REF6,files=dig,offline=True,independent=False))
    for k,h in jsonread(V6/'final.json')['files'].items():check(ROOT/k,h)
    print(len(dig),sha(V6/'final.json'))
if __name__=='__main__':
    if sys.argv[1]=='final':final6()
    else:audit(sys.argv[1])
