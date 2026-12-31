from p4768_panel import *
from functools import lru_cache
import csv
M=R/'main';G=R/'decode';N=1152
rows=read(R/'rows.json');rr=rows[N:];d=read(R/'llama.json')
obj,lang,task,style,frame=[np.array([r[k]for r in rr])for k in ('obj','lang','task','style','frame')]
idx=np.arange(len(rr));sel=read(M/'lock.json')['selection']
@lru_cache(12)
def draws(n):return np.random.default_rng(4768).multinomial(n,[1/n]*n,4000)/n
def ci(x,i=idx,blocks=obj):
    if not len(i):return None
    _,group=np.unique(blocks[i],return_inverse=True)
    v=np.bincount(group,weights=np.asarray(x,float)[i])/np.bincount(group)
    return [float(v.mean()),*np.percentile(draws(len(v))@v,[2.5,97.5]).tolist()]
def setup():
    global f,ix,arms,held,win,pairs,good,partner,columns
    audit=read(M/'audit.json');arms=audit['arms'];ix=arms.index
    f=dict(np.load(M/'scores.npz'));win=f['ids'][:,:,0];good=~np.isin(idx,audit['changed'])
    assert good.all()
    pairs=f['pairs'];partner=idx.copy();partner[pairs[0]]=pairs[1];partner[pairs[1]]=pairs[0]
    columns=['partner','otherStyle','otherTask']
    held=idx[frame==1]
def panel(i):
    out={}
    for k in columns:
        j=i[partner[i]!=i]if k=='partner'else i
        base=f[k+'Gap'][:,0];x=base[:,None]-f[k+'Gap']
        err=np.abs(x)
        effect={a:ci(x[:,s],j)for s,a in enumerate(arms)}
        z=out[k]=dict(n=len(j),different=int((win[j,0]!=f[k+'Id'][j]).sum()),margin=ci(base,j),loss=effect,vs={})
        for a,b in [('objCut','objCtl'),('objCut','objWrong'),('fmtCut','fmtCtl'),('fmtCut','fmtWrong'),('objCut','fmtCut'),('objGroup','fmtGroup'),('objGroup','groupCtrl'),('fmtGroup','groupCtrl'),('groupBoth','groupCtrl')]:
            z['vs'][a+'-'+b]=ci(x[:,ix(a)]-x[:,ix(b)],j)
        for a,b in [('cutBoth','allBack'),('ctrlBack','allBack'),('cutBoth','objBack'),('cutBoth','fmtBack'),('cutBoth','terminalBack')]:
            z['vs']['err_'+a+'-'+b]=ci(err[:,ix(a)]-err[:,ix(b)],j)
    for j,key in enumerate(arms):
        changed=win[i,0]!=win[i,j];base=win[i,0]!=win[i,ix('cutBoth')]
        out.setdefault('arms',{})[key]=dict(n=len(i),flips=int(changed.sum()),restored=int((base&~changed).sum()),new=int((~base&changed).sum()),space=int((win[i,j]==220).sum()),
           delta=ci(f['gap'][:,j]-f['gap'][:,0],i),terminalSign=(f['terminal'][i,0]*f['terminal'][i,j]<0).sum(0).tolist(),
           h14Change=ci(np.linalg.norm(f['h14'][:,j]-f['h14'][:,0],axis=-1),i),
           rawMove=[ci(abs(f['raw'][:,j,g:g+8]-f['raw'][:,0,g:g+8]).mean(1),i)for g in [0,8]])
    return out
def forecast(i):
    p=np.load(M/'prediction.npz');out={}
    for k,x in zip(['emb','hs8','hs14'],p['pred']):
        yes=x[i,2]>0;y=win[i,0]==220
        out[k]=dict(n=len(i),TP=int((yes&y).sum()),FP=int((yes&~y).sum()),FN=int((~yes&y).sum()),
          gap=ci(abs(x[:,2]-f['gap'][:,0]),i),z=ci(abs(x[:,:2]-f['terminal'][:,0]).mean(1),i))
    return out
def summarize():
    setup()
    assert np.array_equal(win, f['ids'][:,:,0])
    db={}
    for domain,i in [('new',held),('old',idx[frame==0]),('all',idx)]:
        db[domain]=panel(i);db[domain]['forecast']=forecast(i)
    db['strata']={}
    for l in range(3):
        for a in range(3):
            for k in range(2):
                i=idx[(lang==l)&(task==a)&(style==k)&(frame==1)]
                db['strata'][LANG[l]+'_'+attr[a]+'_'+str(k)]=dict(n=len(i),negative=(f['terminal'][i,0]<0).sum(0).tolist(),space=int((win[i,0]==220).sum()),mean=f['terminal'][i,0].mean(0).tolist(),
                 leaders=[[int(t),int(count)]for t,count in collections.Counter(win[i,0]).most_common(4)])
    r=held[style[held]==0]
    db['switch']=dict(n=len(r),sign=(f['terminal'][r,0]*f['terminal'][r+1,0]<0).sum(0).tolist(),
       signedGap=ci(np.where(style==0,f['gap'][idx^1,0]-f['gap'][:,0],0),r),ablateGap={a:float((f['gap'][r+1,ix(a)]-f['gap'][r,ix(a)]).mean())for a in arms})
    write(R/'stats.json',db)
    for k in columns:
        z=db['new'][k];print(k,z['n'],z['different'],{a:round(c[0],4)for a,c in z['loss'].items()if a in arms[2:17]})
        print('ci',[(a,np.round(c[1:],4))for a,c in z['vs'].items()if a in ['objCut-objWrong','fmtCut-fmtWrong','objCut-fmtCut','err_cutBoth-allBack','err_ctrlBack-allBack']])
    for k in ['objCut','fmtCut','cutBoth','allBack','ctrlBack','terminalBack','groupBoth','groupCtrl','head14Off']:
        a=db['new']['arms'][k];print(k,a['flips'],a['restored'],a['new'],a['terminalSign'])
    print(db['new']['forecast'])
if __name__=='__main__':summarize()
