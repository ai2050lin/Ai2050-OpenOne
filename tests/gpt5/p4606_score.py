from p4606_eval import *
import csv
def score6(tag):
    d=ok6(tag);tags=jsonread(d.parent/'offline_plan.json')['design']
    ld=V6/tags['train']/'local';sd=V6/tags['seed']/'local'
    check(ld/'index.json',tags['ti']);check(sd/'index.json',tags['si'])
    sel,pairs,z,ix,_,far=ids5()
    colors=np.array([q['gold']for q in pairs])
    ext=np.load(sd/'extscore.npy').argmax(-1)
    base=np.load(G/'base.npy');first=np.load(SR/'scores.npz')['right0']
    def relboth(a):return rel(np.repeat(a[:,None],2,axis=1))
    orig=relboth(base[ix].reshape(32,16,11));assoc=relboth(first[:32]).astype(float)
    ref=orig.argmax(-1);post=assoc.argmax(-1)
    clean=(ref[:,:,target]==colors[:,None,None]).all((1,2))
    raw=np.load(d/'scores.npz')
    allp={};summary={};rows=[];traces={};idx=np.arange(32)
    def measure(p,part):
        y=p.argmax(-1);ok=y==z[:,None,None]
        safe=y==ref;initial=y==post
        h=ok[:,:,target];b=~safe[:,:,protected]
        goal=h.all(-1);keep=~b.any(-1);joint=keep&goal
        def rate(a):return float(a[part].mean())
        count=lambda a:[int(a[part].sum()),int(a[part].all(1).sum())]
        dest=y[:,:,protected]
        return dict(n=int(part.sum()),cleanN=int((part&clean).sum()),teacher=rate(ok[:,:,0]),target=rate(h),
            held=rate(ok[:,:,[1,3,4,12,13]]),alias=rate(ok[:,:,[3,4,13]]),latin=rate(ok[:,:,[0,1,12]]),
            aliasHeld=rate(ok[:,:,[4,13]]),damage=rate(b),additional=rate(~initial[:,:,protected]),
            leaf=rate(~safe[:,:,[2,5,8,11]]),neighbor=rate(~safe[:,:,[6,7,9,10,14,15]]),
            trainedDamage=rate(~initial[:,:,[2,6,7,8]]),hiddenDamage=rate(~initial[:,:,[5,9,10,11,14,15]]),
            cleanStrict=count(joint&clean[:,None]),strict=count(joint),goal=count(goal),keep=count(keep),
            hits=int(h[part].sum()),bad=int(b[part].sum()),toNew=int((b&(dest==z[:,None,None]))[part].sum()),
            toOther=int((b&(dest==(8-z[:,None,None])))[part].sum()))
    subsets=dict(all=sel>=0,main=sel<82,outer=sel>=82,blue=z==1,purple=z==7,clean=clean)
    for k,j in labels6()[::2]:
        a=np.stack([raw[k+str(s)]for s in range(2)])
        y=rel(a[:,:512].reshape(2,32,16,11).transpose(1,0,2,3)).astype(float)
        allp[k]=y;top=y.argmax(-1)
        o={g:measure(y,p0)for g,p0 in subsets.items()}
        d0=y-assoc
        gain=d0[idx,:,0,z]-d0[idx,:,0,colors]
        design=np.eye(11)[z]-np.eye(11)[colors]
        shift=np.linalg.lstsq(design,gain,rcond=None)[0].T
        o['uniform']=measure(assoc+shift[None,:,None],subsets['all'])
        if a.shape[1]>=768:
            e=a[:,512:768].argmax(-1)
            o['external']=dict(n=int(e.size),changed=int((e!=ext[0]).sum()),edit=int((e!=ext[1]).sum()),
                        original=float((e!=ext[0]).mean()),increment=float((e!=ext[1]).mean()))
        if a.shape[1]==1024:
            f=a[:,768:].argmax(-1)
            o['far']=dict(n=int(f.size),changed=int((f!=base[far].argmax(-1)).sum()),edit=int((f!=first[32:].reshape(-1,11).argmax(-1)).sum()))
        for i,pair in enumerate(pairs):
            for s in (0,1):
                hit=int((top[i,s,target]==z[i]).sum())
                bad=int((top[i,s,protected]!=ref[i,s,protected]).sum())
                rows.append([sel[i],pair['family'],k,*[v['id']for v in pair['ab'][::1-2*s]],int(z[i]),hit,bad,int(hit==6 and not bad),*top[i,s]])
        summary[k]=o
        v=o['all']
        print(k,v['hits'],v['bad'],round(v['teacher'],4),round(v['held'],4),v['goal'],v['strict'],o.get('external',{}).get('changed'))
    def margins(y):
        q=y.copy();a=q[idx,:,:,z];q[idx,:,:,z]=-np.inf
        return a-np.logaddexp.reduce(q,-1)
    batch={}
    for k in ('XY','YX'):
        pts=[assoc,allp[k+'_mid'],allp[k]]
        v=np.stack([margins(x)for x in pts])
        ok=np.stack([x.argmax(-1)==z[:,None,None]for x in pts])
        safe=np.stack([x.argmax(-1)==ref for x in pts])
        result={}
        for flag,mask in [('first',batch6(k,0)),('second',batch6(k,2))]:
            test=ok[:,mask][:,:,:,target]
            teach=ok[:,mask,: ,0];h=ok[:,mask][:,:,:,[1,3,4,12,13]]
            change=lambda a:dict(count=a.sum(tuple(range(1,a.ndim))).tolist(),lost=int((a[1]&~a[2]).sum()),
                kept=int((a[1]&a[2]).sum()),new=int((~a[1]&a[2]).sum()))
            result[flag]=dict(teacher=change(teach),goal=change(test),held=change(h),
             bad=(~safe[:,mask][:,:,:,protected]).sum((1,2,3)).tolist(),meanF=v[:,mask][:,:,:,target].mean((1,2,3)).tolist())
        batch[k]=result
    v,w=[allp[k].argmax(-1)for k in ['XY','YX']]
    batch['change']=dict(target=int((v[:,:,target]!=w[:,:,target]).sum()),damage=int((v[:,:,protected]!=w[:,:,protected]).sum()),
        earliest=sum(batch[k]['first']['goal']['count'][2]for k in ('XY','YX')),latest=sum(batch[k]['second']['goal']['count'][2]for k in ('XY','YX')))
    save(V6/'summary.json',summary);save(V6/'batch.json',batch)
    with (V6/'edits.csv').open('w',encoding='utf8',newline='')as f:
        w=csv.writer(f);w.writerow(['pair','family','arm','teach','neighbor','new','hit','damage','pass',*[f'q{k0}'for k0 in range(16)]]);w.writerows(rows)
if __name__=='__main__':score6(sys.argv[1])
