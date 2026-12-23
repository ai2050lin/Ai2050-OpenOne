"""Check the rolling predictors on the same released contrasts and hue scores."""
from p4557_rolling import *
def run(d,store):
    mat=doc();sub=mat['subjects'];pairs=mat['pairs'];ij=np.array([r['ids']for r in pairs]);a,b=ij.T
    v=field('rolling');base=field('gates')
    z=v['stats'].astype(float).reshape(8,len(sub),4,6,6)
    s=v['score'][...,:11].astype(float)
    ref=base['score'][...,:2,:11].astype(float);nm=classify(ref)
    top=classify(s);truth=np.array([r['gold']for r in sub])[:,None,None]
    y=center(np.concatenate([ref,s],3));x=(y[a]-y[b]).mean(1);loss=sq(x-x[:,:,:1])
    score=score49(v['sim'].astype(float)).mean(-1)
    rows=[];results=[];cases=[];hues=[];units=[];cum=[]
    for j,key in enumerate(ARMS):
        _,r,chance=simdata(mat,v,j)
        for g,i,agg in sets(pairs):
            for tag,sl in [('both',slice(None)),('common',slice(0,1)),('scientific',slice(1,2))]:
                e=loss[i,sl].mean(1).T;den=e[1];cur=e[j+2]
                terms={label:((e[k+2]-cur),den)for k,label in enumerate(['vsLocal','vsRoll','vs64','vsActive','vsFrozen','vsNoCarry'])}
                terms['G']=(den-cur,den)
                rows.append(add(dict(**g,form=tag,arm=key),agg,dict(match=score[j,i],delta=score[j,i]-score[0,i]),terms))
        ix=np.flatnonzero(chance>0)
        for g,m,agg in sets([sub[h]for h in ix]):
            i=ix[m]
            results.append(add(dict(**g,arm=key),agg,dict(direct=r[i,0].mean((1,2)),centered=r[i,1].mean((1,2))),{}))
        for g,i,agg in sets(sub):
            ok=top[i,...,j]==truth[i];nat=nm[i,...,0]==truth[i];bad=nat&(nm[i,...,1]!=truth[i])
            hues.append(dict(**g,arm=key,correct=int(ok.sum()),nPrompts=ok.size,broken=int(bad.sum()),back=int((bad&ok).sum()),
                damaged=int((nat&~ok).sum()),flip=int((top[i,...,j]!=nm[i,...,0]).sum()),all4=int(ok.all((1,2)).sum())))
            for label,layer in [(str(k),slice(k,k+1))for k in range(8)]+[('1to7',slice(1,8))]:
                u,h,p,q,amp,n=z[layer][:,i][:,:,:,j].sum((0,2)).T
                tok=base['stats'].reshape(8,len(sub),4,19)[layer][:,i][:,:,:,0].sum((0,2))
                units.append(add(dict(**g,level=label,arm=key),agg,dict(tokens=tok),dict(
                    down=(u-h,u),product=(p-q,p),energy=(amp,u),overlap=(n,256*tok))))
        for i,it in enumerate(sub):
            if it['code']not in ['CAVE8','LIPR','SIDI2','SACA8','TRCE9']:continue
            match=np.flatnonzero((ij==i).any(1))
            cases.append(dict(code=it['code'],arm=key,pairs=len(match),matched=score[j,match].sum()*2,top=top[i,:,:,j].tolist(),gold=it['gold'],
                G=1-loss[match,:,j+2].sum()/loss[match,:,1].sum()))
    for tag,vs in [('contrast',rows),('retrieval',results),('behavior',hues),('forecast',units),('cases',cases)]:check41(d,tag+'.csv',vs,store)
    pack(d,'summary.npz',dict(loss=loss,top=top),store)
if __name__=='__main__':
    calc(protocol('recovery',dict(SPEC,fix2='Same axis order fix for z as token counts.',fix='Use independent slice after selecting species to avoid numpy advanced indexing axis move in failed feedback.',method="Same as gatecheck, compare rolling against ablations holding final MLP-only injection and 256 changes fixed. Per-layer squared error and captured fraction of natural 256 largest product changes (nonzero predicted), 64 unit diagnostic."),['recovery','carry','feedback','rolling','gates'],['gates','rolling']),run)
