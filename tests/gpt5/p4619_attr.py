from p4619_solve import *
def main():
    d=verified19('capture1');check_write(N,1<<24)
    res={};rr=read(N/'rows.json')[408:]
    y=np.load(d/'scores.npy')[408:].astype(float)
    for k,start,end in [('flowering_time',11,15),('leaf_phyllotaxis',15,17)]:
        rows=[r for r in rr if r['kind']==k][2::2]
        gold=np.array([r['answer']for r in rows])
        genera=np.array([r['name'].split()[0]for r in rows])
        names,inv=np.unique(genera,return_inverse=True)
        q=y[[r['kind']==k for r in rr],start:end].reshape(-1,2,end-start)
        raw=q[1:];pred=raw.argmax(-1)
        prior=q[0].argmax(-1)
        assert len(rows)==len(pred)
        n=end-start;label=np.eye(n)[gold]
        C=np.eye(len(names))[inv].T
        count=C@label;w=np.bincount(gold)
        mat=boot(len(names))
        num=C@(label*(pred==gold[:,None]).mean(1)[:,None])
        mult=np.zeros((len(mat),len(names)),int)
        np.add.at(mult,(np.arange(len(mat))[:,None],mat),1)
        ci0=np.quantile(((mult@num)/(mult@count)).mean(1),[.025,.975])
        within=[];both=[];excess=[]
        for a in range(len(names)):
            sel=inv==a
            if (count[a]>0).sum()<2:continue
            within.append(int(sel.sum()))
            both.append(float((pred[sel]==gold[sel,None]).all(1).mean()))
            excess.append(float((pred[sel]==gold[sel,None]).mean()-(pred[sel,:,None]==gold[None,None,sel]).mean()))
        for name,p in [('raw',pred),('minus_unknown',(raw-q[0]).argmax(-1))]:
            ok=p==gold[:,None]
            h=np.array([ok[gold==i].mean(0) for i in range(n)])
            res[k+'_'+name]=dict(count=w.tolist(),genera=len(names),prior=prior.tolist(),pred=np.bincount(p.flatten(),minlength=n).tolist(),
                byClass=h.tolist(),macro=h.mean(0).tolist(),ciMean=ci0.tolist()if name=='raw' else None,
                accuracy=ok.mean(0).tolist(),both=int(ok.all(1).sum()),same=int((p[:,0]==p[:,1]).sum()),
                chance=1/n,mixedGenera=len(within),mixedNames=sum(within),mixedExcess=float(np.mean(excess))if name=='raw'and within else None)
            r=res[k+'_'+name];print(k,name,r['count'],r['genera'],r['prior'],r['pred'],np.round(r['macro'],3),np.round(ci0,3),r['both'],len(within),sum(within),r['mixedExcess'])
    write(N/'attr.json',res)
if __name__=='__main__':main()
