"""Independent threshold counts in target-relative order, and accounting of selected additional doses."""
from p4607_match import *
import csv
def count7(y,ref,z):
    base=ref[None,:,:]
    r=np.stack([y[j][:,perm[j]]for j in (0,1)])
    b=np.stack([ref[:,perm[j]] for j in (0,1)])
    hit=r[:,:,target]==z[None,:,None]
    bad=r[:,:,protected]!=b[:,:,protected]
    success=hit.all(-1)&~bad.any(-1)
    return dict(teach=int(hit[:,:,0].sum()),directions=hit[:,:,0].sum(1).tolist(),hit=int(hit.sum()),
        damage=int(bad.sum()),strict=int(success.sum()),pair=int(success.all(0).sum()),goals=int(hit.all(-1).sum())),hit,bad
def audit(tag):
    d=ok7(tag);p=jsonread(d.parent/'offline_plan.json')['design'];ld=ok7(p['train'])
    ck=jsonread(d/'check.json');tr=np.load(ld/'trace.npz')
    s=jsonread(V7/(tag+'_score.json'));check(d/'index.json',s['source'])
    n=0;z=ids5()[2];ix=ids5()[3];base=np.load(G/'base.npy')[ix].reshape(32,16,11).argmax(-1)
    raw=np.load(d/'scores.npz')
    rows=list(csv.DictReader((V7/(tag+'_edits.csv')).open(encoding='utf8')))
    assert len(rows)==768
    for k in ARMS:
        item=s['arms'][k];mid=[];r0=[]
        for it,name in enumerate(['mid','final']):
            y=np.stack([raw[k+str(j)+str(it)][:512].reshape(32,16,11).argmax(-1)for j in (0,1)])
            score0,hit,bad=count7(y,base,z)
            q=item[name];assert all(q[x]==v for x,v in score0.items())
            mid.append(hit);r0.append(bad)
            for j in (0,1):
                for i in range(32):
                    row=rows[n];n+=1
                    assert row['order']==k and int(row['side'])==j and int(row['stage'])==it+1
                    assert [int(row['r'+str(l)])for l in range(16)]==y[j,i].tolist()
                    assert int(row['hit'])==hit[j,i].sum()and int(row['damage'])==bad[j,i].sum()
        for it,level in enumerate(['first','second']):
            mask=mask7(k,it);assert mask.sum()==16 and (z[mask]==1).sum()==8 and mask[:24].sum()==12
            for key,a in [('goals',mid),('damage',r0),('teacher',[x[:,:,:1]for x in mid])]:
                x,y=[b[:,mask] for b in a]
                q=item[level][key];assert q['series'][1:]==[int(x.sum()),int(y.sum())]
                assert (q['kept'],q['new'],q['lost'])==((x&y).sum(),(~x&y).sum(),(x&~y).sum())
    pred=jsonread(V7/(p['train']+'_prediction.json'))
    for it in range(2):
        key='all_'+['first','second'][it]
        true=[];fore=[];f=np.load(ld/f'forecast{it}.npz')
        for k,j,l in jobs7()[:8]:
            a=l+str(it);sub=take7(j)[32:];tgt=base.ravel()[(np.arange(32)[:,None]*16+tp).ravel()[sub]]
            q=tr[a+'_end'][32:].astype(float)
            data=np.concatenate([f[a][:,32:],np.zeros((4,128,1))],2)
            e=data-q[None];y=e[:,np.arange(128),tgt]
            fore.append(np.sum((e-y[:,:,None])**2,axis=(1,2)))
            true.append(int((q.argmax(1)!=tgt).sum()))
        v=pred[key]['protect'];assert sum(true)==v['miss']
        assert np.allclose(np.sqrt(np.sum(fore,0)/(128*8*10)),[v['methods'][x]['rms']for x in ['zero','linear','scale','quadratic']],atol=1e-9,rtol=0)
    report=dict(rows=n,paths=12,stepRelative=max(abs(v/2.4-1)for v in ck['step'].values()),forecastBoundaryCount=20480,tag=tag)
    save(V7/'audit.json',report);print(report)
def extra(tag):
    d=ok7(tag);p=jsonread(d.parent/'offline_plan.json')['design']
    item=jsonread(d/'selected.json');check(d/'teacher.npy',item['hash'])
    src=V7/p['train']/'local';weights=jsonread(src/'stats.json')
    sel,pairs,z,ix,_,_=ids5()
    base=np.load(G/'base.npy')[ix].reshape(32,16,11).argmax(-1)
    pre=np.load(SR/'scores.npz')['right0'][:32]
    result={};agg={}
    if (d/'scores.npz').exists():raw=np.load(d/'scores.npz')
    for g,(a,b0)in enumerate(item['sets']):
        i=item['slots'][g];assert i==pick(item['counts'][g])
        if i is None:continue
        length=grid[i];orders={};common=[]
        for k in (a,b0):
            y=np.stack([raw[k+str(j)].reshape(32,16,11)for j in range(2)])
            r,hit,bad=count7(y.argmax(-1),base,z)
            assert r['directions']==item['counts'][g][i][int(k==b0)]
            gold=np.array([v['gold']for v in pairs]);idx=np.arange(32);gain=[]
            for j in (0,1):
                diff=y[j,:,j*6]-pre[:,j*6]
                gain.append(diff[idx,z]-diff[idx,gold])
            offset=np.linalg.lstsq(np.eye(11)[z]-np.eye(11)[gold],np.array(gain).T,rcond=None)[0].T
            r['uniform']=count7((pre[None]+offset[:,None,None]).argmax(-1),base,z)[0]
            r['budget']=[weights[k+str(j)+'0']['length']+length/2.4*weights[k+str(j)+'1']['length']for j in range(2)]
            assert max(abs(q/(length+2.4)-1)for q in r['budget'])<.001
            orders[k]=r;common.append((hit,bad))
        both=common[0][0][:,:,0]&common[1][0][:,:,0]
        result[a]=dict(second=length,orders=orders,common=int(both.sum()),paired=[[int(q[both].sum())for q in w]for w in common])
    save(V7/(tag+'_score.json'),result);print(result)
def final7():
    for k in ['seed1','train1','eval1','match1']:
        if (V7/k).is_dir():ok7(k)
    base=Path(__file__).parent
    items=list(base.glob('p4607_*.py'))+[u for u in V7.rglob('*')if u.is_file()and u!=V7/'final.json']
    dig={v.relative_to(ROOT).as_posix():sha(v)for v in sorted(items)}
    save(V7/'final.json',dict(phase=4607,source=REF7,files=dig,offline=True,independent=False))
    for k,h in jsonread(V7/'final.json')['files'].items():check(ROOT/k,h)
    print(len(dig),sha(V7/'final.json'))
if __name__=='__main__':
    tag=sys.argv[1]
    if tag=='final':final7()
    elif tag.startswith('match'):extra(tag)
    else:audit(tag)
