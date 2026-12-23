"""Predictive success on local units vs downstream state and actual answers."""
from p4557_gates import *
def run(d,store):
    mat=doc();sub=mat['subjects'];pairs=mat['pairs'];ij=np.array([r['ids']for r in pairs])
    v=field('gates');z=v['stats'].astype(float).reshape(8,len(sub),4,19)
    s=v['score'][...,:11].astype(float)
    top=classify(s);correct=top==np.array([r['gold']for r in sub])[:,None,None,None]
    x=center(s)
    y=(x[ij[:,0]]-x[ij[:,1]]).mean(1)
    loss=sq(y-y[:,:,:1])
    sign=score49(v['sim'].astype(float)).mean(-1)
    pred=[];pairs0=[];hits=[];roster=[]
    for g,i,agg in sets(sub):
        for label,level in [(str(k),slice(k,k+1))for k in range(8)]+[('1to7',slice(1,8))]:
            r=z[level][:,i].sum((0,2)).T
            denom=K*r[0]
            q=dict(overlap=(r[1],denom),active=(r[2],denom),offset=(r[3],denom),adv=(r[1]-r[2],denom),
                totalOracle=(r[5],r[4]),selected=(r[6],r[4]),activeE=(r[7],r[4]),productG=(r[4]-r[8],r[4]),rotRatio=(r[18],r[17]))
            for k,name in enumerate(ARMS[3:],10):q[name]=(r[9]-r[k],r[9])
            pred.append(add(dict(**g,level=label),agg,dict(n=r[0]),q))
        nat=correct[i,...,0];bad=nat&~correct[i,...,1]
        for j,arm in enumerate(ARMS):
            ok=correct[i,...,j]
            hits.append(dict(**g,arm=arm,correct=int(ok.sum()),nPrompts=ok.size,broken=int(bad.sum()),back=int((bad&ok).sum()),
                damaged=int((nat&~ok).sum()),flip=int((top[i,...,j]!=top[i,...,0]).sum())))
    results=[]
    for j in range(len(ARMS)):
        _,r,chance=simdata(mat,v,j)
        results.append(r)
        for g,i,agg in sets(pairs):
            for tag,sl in [('both',slice(0,2)),('common',slice(0,1)),('scientific',slice(1,2))]:
                def e(k):return loss[i,sl,k].mean(1)
                base=e(1);now=e(j)
                pairs0.append(add(dict(**g,arm=ARMS[j],form=tag),agg,dict(match=sign[j,i],vsC=sign[j,i]-sign[1,i],
                      vsActive=sign[j,i]-sign[5,i],vsRot=sign[j,i]-sign[6,i]),
                    dict(G=(base-now,base),gainActive=(e(5)-now,base),gainRot=(e(6)-now,base),gainUp=(e(9)-now,base))))
    ret=[];ix=np.flatnonzero(chance>0)
    for g,m,agg in sets([sub[k] for k in ix]):
        i=ix[m]
        for j,h in enumerate(ARMS):
            ret.append(add(dict(**g,arm=h),agg,dict(direct=results[j][i,0].mean((1,2)),centered=results[j][i,1].mean((1,2))),{}))
    for i,r in enumerate(sub):
        if r['code']not in ['CAVE8','LIPR','SIDI2','SACA8','TRCE9']:continue
        idx=np.flatnonzero((ij==i).any(1))
        for j,h in enumerate(ARMS):
            roster.append(dict(code=r['code'],arm=h,pairs=len(idx),matched=sign[j,idx].sum()*2,top=top[i,:,:,j].tolist(),gold=r['gold'],
               rank=results[j][i].mean((1,2)).tolist(),G=1-float(loss[idx,:,j].sum()/loss[idx,:,1].sum())))
    for label,rows in [('forecast',pred),('behavior',hits),('contrast',pairs0),('retrieval',ret),('cases',roster)]:check41(d,label+'.csv',rows,store)
    pack(d,'outputs.npz',dict(loss=loss,top=top,rank=np.array(results)),store)
if __name__=='__main__':
    spec=dict(SPEC,metrics="Layer-wise top K overlap vs actual top changes in product, captured target energy, G relative to zero change on down output. Primary B1..7. Mean two prefixes before centered A-B squared error relative to natural, denominator C; same-direction and multiway checks. Truth is unique top hue on distinct prompts. Report successes, new failures and dose-matched rotation, no coordinate edit.")
    calc(protocol('gatecheck',spec,['gatecheck','gates'],['gates']),run)
