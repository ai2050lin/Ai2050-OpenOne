from p4637_dynamic import *
def main():
    check_write(I,1<<29)
    doc=read(I/'design.json');rr=doc['rows'];d=valid('dynamic1');r=valid('reload1')
    X=np.load(r/'scores.npy').astype(float)
    a=read(r/'audit.json');b=read(d/'info.json');pp=b['panel']
    assert a['adapter']==sha(d/'adapters.npz') and pp==panel(doc)
    raw=X[:,0]
    def classify(w):
        y=w[:,:,:11].argmax(2);y[:,12:16]=w[:,12:16,11:13].argmax(2)
        return y
    def gap(w):return w[:,:,1]-np.delete(w[:,:,:11],1,axis=2).max(2)
    y0=classify(raw);gold=np.array([rr[i]['gold']for i,j,k in pp])
    ok=(y0[:,:8]==gold[:,None]).all(1)
    def both(m):return int(m.reshape(-1,2).all(1).sum())
    assert (ok[::2]==ok[1::2]).all()
    out=dict(eligible=both(ok),n=len(pp),arms={},matched={},cases=[],paths={})
    data=dict(zip(a['arms'],X.transpose(1,0,2,3)))
    w=raw.copy();w[:,:,1]+=1-gap(raw)[:,0:1];data['uniform']=w
    L=[2,3,6,7];K=[0,1,4,5];guards=[L,list(range(8,12)),list(range(12,16)),[16,17]]
    arms={}
    for key,w in data.items():
        change=classify(w)!=y0;teach=classify(w)[:,K]==1
        damage=np.array([change[:,idx].sum(1)for idx in guards]).T
        safe=damage.sum(1)==0
        strict=safe&teach.all(1);wide=safe&teach[:,::2].all(1)
        leak=abs(contrastW(w[:,2:4,:11])-contrastW(raw[:,2:4,:11])).max((1,2))
        arms[key]=(teach[:,0],damage,leak,teach,safe)
        rec={}
        for k,m in [('all',np.ones_like(ok)),('ok',ok)]:
            cnt=lambda z:int((z&m).sum())
            rec[k]=dict(n=int(m.sum()),teach=teach[m].sum(0).tolist(),target=cnt(teach.all(1)),safe=cnt(safe),strict=cnt(strict),wide=cnt(wide),both=both(strict&m),bothWide=both(wide&m),damage=damage[m].sum(0).tolist(),neighbourChange=int(change[m,2:4].sum()),neighbourAlt=int(change[m,6:8].sum()),medianLeak=float(np.median(leak[m])),medianGap=float(np.median(gap(w)[m,0])))
        out['arms'][key]=rec
    for l,j in [('static','dynamic'),('matched','adaptive')]:
        m=ok&arms[l][0]&arms[j][0];err=arms[j][1].sum(1)-arms[l][1].sum(1)
        out['matched'][l]=dict(n=int(m.sum()),static=int(arms[l][1][m].sum()),dynamic=int(arms[j][1][m].sum()),better=int((m&(err<0)).sum()),worse=int((m&(err>0)).sum()),idx=np.where(m)[0].tolist())
    for h,(i,j,k) in enumerate(pp):
        out['cases'].append(dict(names=[rr[v]['name']for v in [i,i+1,j,j+1]],ok=bool(ok[h]),classes={z:classify(w)[h].tolist()for z,w in data.items()},gap={z:gap(w)[h,:8].tolist()for z,w in data.items()}))
    tape=np.load(d/'path.npz');actual=np.concatenate([tape['y'],data['adaptive'][:,[0,2,3],:11][None]])
    norm=np.array(b['norm']);assert np.allclose(norm[:,2],tape['norm'][-1],atol=1e-5)
    out['normMedian']=np.median(norm,axis=0).tolist()
    out['pathCos']=np.median(tape['cos'],axis=1).tolist()
    out['replay']=float(abs(actual[0]-raw[:,[0,2,3],:11]).max())
    assert out['replay']<.002
    u=contrastW(actual)
    def full(x):return np.insert(x,9,0.,axis=-1)
    for label0,m in [('ok',ok),('all',np.ones_like(ok))]:
        def lead(x):return full(x).argmax(-1)
        def crossing(positions):return np.where(positions.any(0),positions.argmax(0)+1,4)
        measured=lead(u[1:,m]);forecast=lead(tape['pred'][:,m])
        v=lead(u[0,m]);damage=(measured[:,:,1:]!=v[None,:,1:]).any(-1)
        pred=(forecast[:,:,1:]!=v[None,:,1:]).any(-1)
        leak=abs(u[1:,m,1:]-u[0,m,1:]).max((2,3))
        error=abs(tape['pred'][:,m,1:]-u[0,m,1:]).max((2,3))
        out['paths'][label0]=dict(teaching=(measured[:,:,0]==1).sum(1).tolist(),predTeach=(forecast[:,:,0]==1).sum(1).tolist(),leakMedian=np.median(leak,axis=1).tolist(),linearMedian=np.median(error,axis=1).tolist(),cross=damage.sum(1).tolist(),predCross=pred.sum(1).tolist(),first=np.bincount(crossing(damage),minlength=5).tolist(),hit=int(((crossing(damage)==crossing(pred))&damage.any(0)).sum()),FP=int((pred.any(0)&~damage.any(0)).sum()))
    write(I/'guard.json',out)
if __name__=='__main__':main()
