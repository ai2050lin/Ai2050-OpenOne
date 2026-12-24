"""Reconcile position contributions with responses. Preserve a separate exploratory ledger."""
from p4609_score import *
def energy(tag,g):
    d=read(R/(tag+'.json'));q=np.load(R/g/'predict.npz')
    with np.load(R/g/'factors.npz')as z:u=z['a'][:,0].astype('d');v=z['b'][:,0].astype('d')
    def cka(h):
        aa,bb=h
        return float(((aa@bb.T)**2).sum()/(np.linalg.norm(aa@aa.T)*np.linalg.norm(bb@bb.T)))
    def ratio(h):return float((h[0]**2).sum()/(h**2).sum())
    out=[]
    for i,p in enumerate(d['pairs']):
        sel=[d['rows'][16*i+j]for j in [0,6]]
        def split(a):return [r[k['start']:k['end']] for k,r in zip(sel,a)]
        def rmPre(a):return [r[k['start']:] for k,r in zip(sel,a)]
        a,b=u[i];j,k=v[i]
        pos=(a@b.T)*(j@k.T)
        k0=pos.sum()
        out.append([cka(u[i]),cka(u[i,:,1:]),cka(rmPre(u[i])),cka(split(u[i])),cka(v[i]),cka(split(v[i])),ratio(a),ratio(b),ratio(j),ratio(k),float((k0-pos[1:,1:].sum())/k0)])
    stats=np.array(out)
    assert np.max(abs(q['metrics'][:,2,0,0,6]-stats[:,0]))<.001
    return dict(mean=stats.mean(0).tolist(),median=np.median(stats,0).tolist(),energy=float(np.median(stats[:,6:8])),sensitivity=float(np.median(stats[:,8:10])),raw=out)
def source():
    path=R/'qs1'
    readstage(path)
    subset=np.load(path/'split.npz')
    assert sha(path/'split.npz')==read(path/'pre.json')['hash']
    y=np.load(path/'effect.npy').astype(float)
    base=np.load(R/'qg2/base.npy')[:,0].astype(float)
    actual=np.load(R/'qa1/edit.npz')['after'][:,0].astype(float)
    pred=np.load(R/'qg2/predict.npz')['pred'][:,0]
    p=subset['forecast']
    error=max(float(abs(p[:,c]+p[:,h]-pred[:,:,[0,6]]).max())for c,h in [(0,1),(3,4)])
    assert error<.001,error
    out=dict(sum_error=error,max_split=float(subset['err'].max()),arms={})
    rows=[];pairs=read(R/'qwen.json')['pairs']
    arr=np.zeros((32,6,2,16))
    for j,name in enumerate(['suffix','rest','equal_name','first','no_first','full']):
        data=[]
        for i,pair in enumerate(pairs):
            z=pair['new']
            def margin(h):return h[...,z]-np.delete(h,z,axis=-1).max(-1)
            for k in [0,1]:
                t=f[k];n=f[1-k]
                h=actual[i,k] if j==5 else y[i,j,k]
                orig=base[i]
                dv=arr[i,j,k]=margin(h)-margin(orig)
                flip=(h.argmax(-1)!=orig.argmax(-1))
                hit=int((h[t].argmax(-1)==z).sum())
                harm=int(flip[n+leaf].sum())
                r=dict(index=i,side=k,arm=name,target=pair['ab'][k]['id'],self=float(dv[t[0]]),adjacent=float(dv[n[0]]),true=avg(dv[t[-2:]]),false=avg(dv[n[-2:]]),leafGain=avg(dv[leaf]),teach=int(h[t[0]].argmax()==z),hit=hit,neighbor=int(flip[n].sum()),leaf=int(flip[leaf].sum()),passed=int(hit==6 and not harm),norm=1. if j in (2,5)else float(subset['ratio'][i,j,k]))
                data.append(r);rows.append(r)
        out['arms'][name]={key:(sum(r[key]for r in data)if key in ['teach','hit','neighbor','leaf','passed']else avg([r[key]for r in data]))for key in list(data[0])[4:]}
    def near(a):return np.stack([a[:,0,6],a[:,1,0]],1)
    for lab,(a,b)in dict(suffix=(0,1),first=(3,4)).items():
        out[lab]=dict(effect=ci(near(arr[:,a]-arr[:,b]).mean(1)),nonlinear=rmse(near(arr[:,5]-arr[:,a]-arr[:,b])),drop=ci(near(arr[:,5]-arr[:,b]).mean(1)))
    with (R/'qwen-source.csv').open('w',encoding='utf-8-sig',newline='')as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return out
if __name__=='__main__':
    check_write(R,2**24)
    if (R/'qs1/done.json').exists():
        s=source();write(R/'source.json',s);print(s)
    else:
        for tag,g in [('glm','gg1'),('qwen','qg2')]:
            e=energy(tag,g);write(R/(tag+'-energy.json'),e);print(tag,e['mean'],e['energy'],e['sensitivity'])
