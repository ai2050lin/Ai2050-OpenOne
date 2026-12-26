"""Check autonomous translation-free transfer, activation alignment and leakage."""
from p4653_evaluate import *
def scores(y):return f(y,np.ones(len(y),int))
def check(tag):
    check_write(B,20<<20)
    data=read(B/'qualification.json');items=data['items'];dirs=data['dirs'];n=len(dirs)
    p=B/(tag[0]+'4')
    for key,h in read(p/'done.json').items():assert sha(p/key)==h
    v=np.load(p/'steps.npz');z=np.load(p/'binding.npz')
    assert max(float(z['err']),float(v['err']))<.002
    base=v['base'].astype('d');y=z['y'].astype('d')
    uniform=base.copy()
    uniform[...,1]+=np.delete(base[:,0,:],1,axis=1).max(-1)[:,None]-base[:,0,1,None]+.25
    variants=dict(joint=y[0],difference=y[1],trueAlone=y[2],true=y[3],wrongAlone=y[4],wrong=y[5],uniform=uniform)
    group=np.array([o['block']for o in dirs])
    pair=np.arange(n)^1;gold=np.array([o['gold']for o in dirs])
    strict=np.array([o['strict']for o in dirs]);qualified=np.array([o['strictAB']for o in dirs])
    assert np.all(base.argmax(-1)[strict]==gold[strict,None])
    assert np.all(base.argmax(-1)[:,::2]==gold[:,None])
    assert np.all(strict[pair]==strict)
    target=items[dirs[0]['a']]['names'][0]
    # Doses and components reassembled without question-specific routing.
    assert np.max(abs(y[2:,:,0][[0,2]]-base[:,0]))<.002
    assert np.max(abs(y[2:,:,0][[1,3]]-y[0,:,0]))<.002
    details={};raw=[]
    def ci(x,mask=None):
        if mask is None:mask=np.ones(n,bool)
        return bootstrap(np.asarray(x,dtype=float)[mask],group[mask])
    rec=B/(tag[0]+'5')
    for key,h in read(rec/'done.json').items():assert sha(rec/key)==h
    replay=np.load(rec/'aligned.npz')
    align=replay['align']
    assert align.shape==(3,n,2) and max(float(replay['old']),float(replay['base']))<.002
    gap=align[:,:,0]-align[:,:,1]
    out={'eligible':int(strict.sum()),'eligibleAB':int(qualified.sum()),'replay':[float(z['err']),float(v['err'])],
         'hs8':dict(base=ci(gap[0]),true=ci(gap[1]),wrong=ci(gap[2]),gain=ci(gap[1]-gap[2]),baseCorrect=int((gap[0]>0).sum()),wrongCorrect=int((gap[2]>0).sum()),trueCorrect=int((gap[1]>0).sum()))}
    adapt={}
    for key,Y in variants.items():
        pred=Y.argmax(-1);hit=pred==1;flip=pred!=base.argmax(-1)
        alias=hit[:,2:6].all(1);teach=hit[:,0];full=hit[:,:6].all(1)
        protect=(~flip[:,6:]).all(1)
        success=full&protect&strict
        proxy=hit[:,::2][:,:3].all(1)&(~flip[:,6::2]).all(1)
        delta=scores(Y)-scores(base)
        net=scores(Y)-scores(variants[key+'Alone'])if key in ('true','wrong')else delta
        x=net[:,2:4].mean(1)-net[:,8:10].mean(1)
        t=net[:,4:6].mean(1)-net[:,10:12].mean(1)
        adapt[key]=dict(zh=x,es=t,d=delta,net=net,hit=hit,flip=flip)
        entry=dict(hit=hit.sum(0).tolist(),flip=flip.sum(0).tolist(),strictFull=int(success.sum()),strictPairs=int((success&success[pair]).sum()//2),
            proxyPairs=int((proxy&proxy[pair]).sum()//2),zh=ci(x),es=ci(t),change=[ci(d)for d in delta.T],
            bAbs=ci(abs(delta[:,6:12]).mean(1)),cAbs=ci(abs(delta[:,12:]).mean(1)))
        for label,mask in dict(all=np.ones(n,bool),strict=strict,taught=teach&strict).items():
            entry[label]=dict(n=int(mask.sum()),teach=int((mask&teach).sum()),rewrite=int((hit[:,1]&mask).sum()),zh=int((hit[:,2]&mask).sum()),es=int((hit[:,4]&mask).sum()),
                 alias4=int((alias&mask).sum()),all6=int((full&mask).sum()),bChange=int((flip[:,6:12].any(1)&mask).sum()),cChange=int((flip[:,12:].any(1)&mask).sum()),
                 protect=int((mask&protect).sum()),teachProtect=int((mask&teach&protect).sum()),zhGap=ci(x,mask),esGap=ci(t,mask))
        details[key]=entry
        for i,o in enumerate(dirs):
            row=dict(direction=i,arm=key,block=o['block'],pair=o['pair'],strict=int(strict[i]),**{k:items[o[k]]['names'][0]for k in 'abc'},dose=v['doses'][i],
                     initial=gap[0,i],alignTrue=gap[1,i],alignWrong=gap[2,i],netZH=x[i],netES=t[i],success=int(success[i]))
            for k in range(18):row.update({f'base{k}':colors[base[i,k].argmax()],f'after{k}':colors[pred[i,k]],f'shift{k}':delta[i,k]})
            raw.append(row)
    both=adapt['joint']['hit'][:,0]&adapt['difference']['hit'][:,0]
    def lead(d):return d[:,0,1]-np.delete(d[:,0],1,axis=-1).max(-1)
    close=both&(abs(lead(y[0])-lead(y[1]))<=.5)
    sub={}
    for key,m in dict(all=np.ones(n,bool),both=both,close=close,strict=close&strict).items():
        d=dict(n=int(m.sum()),blocks=int(len(set(group[m]))),teach=[ci(lead(x),m)for x in y[:2]])
        for label,idx in [('B',slice(6,12)),('C',slice(12,18)),('Borigin',slice(6,7)),('Brewrite',slice(7,8))]:
            a,b=[abs(adapt[k]['d'][:,idx]).mean(1)for k in ['joint','difference']]
            d[label]=[ci(a,m),ci(b,m),ci(b-a,m)]
            d[label+'Flip']=[int((adapt[k]['flip'][:,idx].any(1)&m).sum())for k in ['joint','difference']]
        sub[key]=d
    net=adapt['true']['zh']-adapt['wrong']['zh']
    out.update(arms=details,compare=sub,alignmentEffect=dict(all=ci(net),strict=ci(net,strict),vsNone=ci(adapt['true']['zh']-adapt['joint']['zh']),spanish=ci(adapt['true']['es']-adapt['wrong']['es'])))
    write(B/(tag+'_arms.json'),out);csvfile(tag+'_directions.csv',raw)
    print(tag,out['hs8'],out['alignmentEffect'])
    for k in ['joint','difference','true','wrong','uniform']:print(k,details[k]['strict'],details[k]['strictPairs'])
if __name__=='__main__':check(sys.argv[1])
