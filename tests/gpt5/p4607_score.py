"""Absolute roles, no mixed boolean indexing across time. Re-evaluate every admissible endpoint."""
from p4607_eval import *
import csv
def score7(tag):
    d=ok7(tag);p=jsonread(d.parent/'offline_plan.json')['design']
    ld=ok7(p['train']);check(ld/'index.json',p['source'])
    ck=jsonread(d/'check.json');step=jsonread(ld.parent/'offline_plan.json')['design']['step']
    need(max(abs(a/step-1)for a in ck['step'].values())<.001,'dose')
    sel,pairs,z,ix,_,far=ids5()
    orig=np.load(G/'base.npy')[ix].reshape(32,16,11)
    pre=np.load(SR/'scores.npz')['right0'][:32]
    ext=np.load(SS/'extscore.npy').argmax(-1)
    raw=np.load(d/'scores.npz');stats=jsonread(ld/'stats.json')
    base=orig.argmax(-1);before=pre.argmax(-1)
    clean=(base[:,[0,1,3,4,6,7,9,10,12,13,14,15]]==np.array([r['gold']for r in pairs])[:,None]).all(1)
    rows=[];track={};results={};tests={};paired={}
    def details(o):
        q=o['ok'];b=o['bad'];s=q.all(-1)&~b.any(-1)
        return dict(teach=int(q[:,:,0].sum()),directions=q[:,:,0].sum(1).tolist(),
            hit=int(q.sum()),alias=int(q[:,:,3:].sum()),aliasHeld=int(q[:,:,4:].sum()),damage=int(b.sum()),
            watched=int(b[:,:,:4].sum()),unseen=int(b[:,:,4:].sum()),leaf=int(b[:,:,[2,3,4,5]].sum()),
            shifts=int(o['shift'].sum()),newDamage=int((b&o['fresh']).sum()),goals=int(q.all(-1).sum()),
            strict=int(s.sum()),pair=int(s.all(0).sum()),cleanN=int(clean.sum()),cleanPair=int((s.all(0)&clean).sum()),
            cleanHit=int(q[:,clean].sum()),cleanDamage=int(b[:,clean].sum()))
    def classify(y):
        out=dict(ok=[],bad=[],shift=[],fresh=[],yt=[],yp=[])
        for j in (0,1):
            a=j*6;b0=6-a
            tt=[a,a+1,12+2*j,a+3,a+4,13+2*j]
            pp=[b0,b0+1,2,8,5,11,b0+3,b0+4,14-2*j,15-2*j]
            assert sorted(tt+pp)==list(range(16))
            yt=y[j][:,tt];yp=y[j][:,pp]
            for key,x in zip(out,(yt==z[:,None],yp!=base[:,pp],yp!=before[:,pp],before[:,pp]==base[:,pp],yt,yp)):out[key].append(x)
        return {k:np.stack(v) for k,v in out.items()}
    prior=classify(np.stack([before,before]))
    for k in ARMS:
        data=[prior];rout={}
        for it in (0,1):
            a=np.stack([raw[k+str(j)+str(it)][:512].reshape(32,16,11)for j in (0,1)])
            y=a.argmax(-1);obs=classify(y);data.append(obs)
            level=details(obs)
            gain=[]
            gold=np.array([r['gold']for r in pairs]);idx=np.arange(32)
            for j in (0,1):
                v=a[j,:,6*j]-pre[:,6*j]
                gain.append(v[idx,z]-v[idx,gold])
                for i in range(32):
                    hits=int(obs['ok'][j,i].sum());bad=int(obs['bad'][j,i].sum())
                    rows.append([sel[i],pairs[i]['family'],k,it+1,j,*[e['id']for e in pairs[i]['ab'][::1-2*j]],
                                 z[i],hits,bad,int(hits==6 and not bad),*y[j,i]])
            design=np.eye(11)[z]-np.eye(11)[gold]
            offset=np.linalg.lstsq(design,np.array(gain).T,rcond=None)[0].T
            level['uniform']=details(classify((pre[None]+offset[:,None,None]).argmax(-1)))
            if it:
                q=np.stack([raw[k+str(j)+'1'][512:].argmax(-1)for j in (0,1)])
                level.update(outside=int((q!=ext[0]).sum()),outsideColor=int((q!=ext[1]).sum()))
            rout['final'if it else 'mid']=level
        results[k]=rout
        track[k]=data
        def compare(seq):
            a,b0,c=seq
            return dict(series=[int(q.sum())for q in seq],lost=int((b0&~c).sum()),kept=int((b0&c).sum()),new=int((~b0&c).sum()))
        for it,name in enumerate(['first','second']):
            mask=mask7(k,it)
            rout[name]=dict(goals=compare([o['ok'][:,mask]for o in data]),teacher=compare([o['ok'][:,mask][:,:,0]for o in data]),
                            damage=compare([o['bad'][:,mask]for o in data]))
        rout['net']=[ck['norm'][k+str(j)]for j in range(2)]
        rout['budget']=[sum(ck['step'][k+str(j)+str(i)]for i in range(2))for j in range(2)]
        r0=rout['final']
        print(k,r0['directions'],*[r0[v]for v in ['hit','damage','watched','unseen','goals','strict','pair','outside']])
    for a,b0 in [('XY','YX'),('UV','VU'),('dXY','dYX'),('XY','dXY'),('YX','dYX')]:
        v,w=track[a][-1],track[b0][-1];ok,other=[o['ok'][:,:,0]for o in (v,w)]
        same=ok&other
        match=abs(int(ok.sum())-int(other.sum()))<=3 and np.max(abs(ok.sum(1)-other.sum(1)))<=3
        subset=lambda o:[int(o[key][same].sum())for key in ('ok','bad')]
        paired[a+'_'+b0]=dict(comparable=bool(match),low=bool(min(ok.sum(),other.sum())<32),intersection=int(same.sum()),
            common=[subset(v),subset(w)],differentTarget=int((v['yt']!=w['yt']).sum()),differentProtected=int((v['yp']!=w['yp']).sum()),
            oneOnly=int((ok&~other).sum()),otherOnly=int((other&~ok).sum()))
        print(a,b0,paired[a+'_'+b0])
    summary=dict(initial=details(prior),arms=results,matches=paired,source=sha(d/'index.json'))
    save(V7/(tag+'_score.json'),summary)
    with (V7/(tag+'_edits.csv')).open('w',encoding='utf8',newline='')as f:
        wr=csv.writer(f);wr.writerow(['pair','family','order','stage','side','teach','other','color','hit','damage','pass',*[f'r{i}'for i in range(16)]]);wr.writerows(rows)
if __name__=='__main__':score7(sys.argv[1])
