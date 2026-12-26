from p4638_dynamic import *
def main():
    check_write(L,1<<27)
    doc=read(L/'design.json');rr=doc['rows'];d=valid('update1');r=valid('reload1')
    X=np.load(r/'scores.npy').astype(float)
    a=read(r/'audit.json');b=read(d/'info.json');pp=b['panel']
    assert a['adapter']==sha(d/'adapters.npz') and pp==rows38(doc)[0]
    raw=X[:,0]
    def classify(w):
        y=w[:,:,:11].argmax(2);y[:,24:28]=w[:,24:28,11:13].argmax(2)
        return y
    def gap(w):return w[:,:,1]-np.delete(w[:,:,:11],1,axis=2).max(2)
    y0=classify(raw);gold=np.array([rr[i]['gold']for i,j,k in pp])
    assert all(rr[i]['gold']==rr[j]['gold']!=1 and rr[i]['id']==rr[i+1]['id'] for i,j,e in pp)
    assert all(pp[k+1][:2]==pp[k][1::-1]for k in range(0,len(pp),2))
    ok=(y0[:,:20]==gold[:,None]).all(1);ab=(y0[:,:8]==gold[:,None]).all(1)
    def both(m):return int(m.reshape(-1,2).all(1).sum())
    assert (ok[::2]==ok[1::2]).all()
    sels=dict(all=np.ones_like(ok),ab=ab,ok=ok)
    out=dict(eligible=both(ok),ab=both(ab),n=len(pp),arms={},matched={},cases=[],paths={})
    data=dict(zip(a['arms'],X.transpose(1,0,2,3)))
    w=raw.copy();w[:,:,1]+=1-gap(raw)[:,0:1];data['uniform']=w
    G=[2,3,6,7,10,11,14,15,18,19];K=[i for i in range(20)if i%4<2]
    guards=[G[:4],G[4:],list(range(20,24)),list(range(24,28)),[28,29]]
    arms={}
    for key,w in data.items():
        change=classify(w)!=y0;teach=classify(w)[:,K]==1
        damage=np.array([change[:,idx].sum(1)for idx in guards]).T
        safe=damage.sum(1)==0
        strict=safe&teach.all(1);wide=safe&teach[:,::2].all(1)
        leak=abs(contrastW(w[:,G[:4],:11])-contrastW(raw[:,G[:4],:11])).max((1,2))
        arms[key]=(teach[:,[0,2]].all(1),damage,leak,teach,safe)
        rec={}
        for k,m in sels.items():
            cnt=lambda z:int((z&m).sum())
            rec[k]=dict(n=int(m.sum()),families=len(set(rr[i]['group'] for j,(i,_,_)in enumerate(pp)if m[j])),teach=teach[m].sum(0).tolist(),taught=cnt(arms[key][0]),aliasAB=cnt(teach[:,[1,3]].all(1)),sci=cnt(teach[:,::2].all(1)),alias=cnt(teach[:,1::2].all(1)),target=cnt(teach.all(1)),safe=cnt(safe),strict=cnt(strict),wide=cnt(wide),both=both(strict&m),bothWide=both(wide&m),damage=damage[m].sum(0).tolist(),medianLeak=float(np.median(leak[m]))if m.any()else None)
        out['arms'][key]=rec
    for k,mask in sels.items():
        m=mask&arms['dynamic'][0]&arms['matched'][0];err=arms['dynamic'][1].sum(1)-arms['matched'][1].sum(1)
        out['matched'][k]=dict(n=int(m.sum()),static=int(arms['matched'][1][m].sum()),dynamic=int(arms['dynamic'][1][m].sum()),better=int((m&(err<0)).sum()),worse=int((m&(err>0)).sum()),idx=np.where(m)[0].tolist())
    for h,(i,j,k) in enumerate(pp):
        out['cases'].append(dict(names=[rr[v]['name']for v in [i,i+1,j,j+1]],ok=bool(ok[h]),ab=bool(ab[h]),classes={z:classify(w)[h].tolist()for z,w in data.items()},gap={z:gap(w)[h,:20].tolist()for z,w in data.items()}))
    tape=np.load(d/'path.npz');norm=np.array(b['norm'])
    out['normMedian']=np.median(norm,axis=0).tolist()
    for z,start in [('dynamic',0),('explicit',42)]:
        r=slice(start,start+42)
        actual=contrastW(data[z][:,[0,4,1,5,2,6,3,7],:11])
        pred=tape['pred'][r];mid=contrastW(tape['mid'][r]);y0=contrastW(tape['start'])
        def stats(x):
            top=np.insert(x,9,0.,axis=-1).argmax(-1)
            return dict(neighbourMoved=int((top[:,4:]!=gold[:,None]).any(1).sum()),median=float(np.median(abs(x-y0)[:,4:].max((1,2)))),sci=int((top[:,:2]==1).all(1).sum()),alias=int((top[:,2:4]==1).all(1).sum()))
        out['paths'][z]=[stats(v)for v in [y0,mid,pred,actual]]
    write(L/'guard.json',out)
if __name__=='__main__':main()
