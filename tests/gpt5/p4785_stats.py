"""Cluster-level contrasts, same-template residual and case ledger."""
from p4785_audit import *
@lru_cache(None)
def boot(n):return np.random.default_rng(4785).multinomial(n,np.full(n,1/n),5000)/n
def ci(y,x):
    s,i=np.unique(slot[x],return_inverse=True)
    if not len(s):return [None]*3
    v=np.bincount(i,weights=y)/np.bincount(i)
    return [float(v.mean()),*np.percentile(boot(len(s))@v,[2.5,97.5]).tolist()]
def frame(x):return len(np.unique(slot[x]))
def center(v,x):
    # External diagnostic: remove group, task, speaker, order and role/letter means; no residual used as predictor.
    keys=np.stack([domain[x],schedule[x],policy[x],cond[x],speaker[x],mode[x],topic[x]],1)
    _,k=np.unique(keys,axis=0,return_inverse=True)
    val=np.stack([np.bincount(k,weights=z)/np.bincount(k)for z in v[x].T],1)
    return v[x]-val[k]
def prediction(nat,pred,data):
    z=nat['z'].astype(float);preds=['mean','h0','h8','h14','h17']
    co=[]
    for label,x in data.items():
        for flag in [0,1]:
            conv=lambda v:center(v,x)if flag else v[x]
            target=conv(z)
            for unit in ['10857','group','peers']+[str(u)for u in units[1:8]]:
                cols=[units.index(int(unit))]if unit.isdigit()else slice(0,8)if unit=='group'else slice(8,16)
                err={k:((conv(pred[k])[:,cols]-target[:,cols])**2).mean(1)for k in preds}
                for k in preds:
                    v=ci(err[k],x)[0];m=ci(err['mean'],x)[0];l=ci(err['h0']-err[k],x);b=ci(err['mean']-err[k],x)
                    co.append(dict(panel=label,residual=flag,node=unit,level=k,n=len(x),frames=frame(x),
                        mse=v,gain=1-v/m if m>0 else None,vsEmbedding=l[0],lo=l[1],hi=l[2],vsMean=b[0],meanLo=b[1],meanHi=b[2],
                        beats=bool(l[1]>0 and b[1]>0)))
    table('forecast',co);return [r for r in co if r['node']in ['10857','group']and r['level']=='h14']
def main():
    ref=natural();pred=dict(np.load(R/'prediction.npz'));A=read(C/'arms.json')
    good=~np.isin(slot,read(R/'audit.json')['excluded']);tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    summary=dict(run=runID);D={};details={};beh=[];beh2=[];sub=[];ds=[];scores=[];events=[];overlap=[];sel={}
    naturalHit=ref['ids'][:,0]==vocab[idx]
    m=ref['option'][ix,idx]-ref['option'][ix,idx^1]
    for code,kind in enumerate(['word','code']):
        for c in [0,1,2]:
            x=ix[((policy>0)==code)&(cond==c)]
            for name,mask in [('all',good),('same',same),('different',~same)]:
                i=x[mask[x]]
                pairs=i[speaker[i]==0]
                beh.append(dict(kind=kind,condition=c,subset=name,n=len(i),hit=int(naturalHit[i].sum()),both=int((naturalHit[pairs]&naturalHit[pairs+1]).sum())if name=='all' else None,mean=float(m[i].mean())))
        x=ix[((policy>0)==code)&(cond==0)]
        far=x+np.where(speaker[x]==0,6,12);near=x+np.where(speaker[x]==0,12,6)
        for name,i,v in [('rival-neutral',x,x+6),('far-near',far,near)]:
            b=ci(naturalHit[i].astype(float)-naturalHit[v],x);delta=ci(m[i]-m[v],x)
            beh2.append(dict(kind=kind,comparison=name,n=len(x),gain=b[0],lo=b[1],hi=b[2],margin=delta[0],marginLo=delta[1],marginHi=delta[2]))
    table('natural',beh);table('naturalPaired',beh2);summary['behavior']=beh
    for kind,arms in A.items():
        for p in stream(kind):
            for r,i in enumerate(p['index']):
                u=idx[i];opt=p['option'][r].astype(float)
                hit=p['ids'][r,:,0]==vocab[u]
                D[int(i)]=(kind,opt[:,u]-opt[:,u^1],hit)
                rec=dict(kind=kind,top=p['ids'][r].tolist(),logits=p['logits'][r].tolist(),option=opt.tolist(),lse=p['lse'][r].tolist(),hit=hit.tolist(),valid=bool(good[i]))
                if kind!='distance':rec.update(up=p['up'][:,r,0].tolist(),applied=p['applied'][:,r,:8].tolist())
                details[int(i)]=rec
    for kind in ('word','code'):
        ids=np.array(sorted(i for i in D if good[i] and D[i][0]==kind),int)
        if not len(ids):continue
        sel[kind]=ids;arms=A[kind];j=arms.index
        v=np.array([D[i][1]for i in ids]);h=np.array([D[i][2]for i in ids])
        assert h[:,0].all()
        up=np.array([details[i]['up']for i in ids])
        for k,arm in enumerate(arms):
            flip=(up[:,0]*up[:,k]<0);err=~h[:,k]
            overlap.append(dict(kind=kind,arm=arm,n=len(ids),flip=int(flip.sum()),lost=int(err.sum()),both=int((err&flip).sum())))
        parts={}
        for tag,mask in [('all',ids>=0),('same',same[ids]),('different',~same[ids]),('role',mode[ids]==1),('letter',mode[ids]==0)]:
            x=ids[mask]
            if not len(x):continue
            def contrast(a,b):return ci(v[mask,j(a)]-v[mask,j(b)],x)
            q=dict(n=len(x),frames=frame(x),arms={},effects={},rescue={})
            for k,a in enumerate(arms):
                l=contrast('clean',a);ok=int(h[mask,k].sum())
                q['arms'][a]=dict(hit=ok,loss=l)
                scores.append(dict(kind=kind,group=tag,arm=a,n=len(x),frames=frame(x),hit=ok,loss=l[0],lo=l[1],hi=l[2]))
            comparisons=[('off27','off24'),('zeroCtrl','zero8'),('zero1','zero8'),('lockPair','off8'),('lockPair','lockWrong')]
            if kind=='code':
                for suffix in ['24','27','Pair']:
                    comparisons += [('same'+suffix,a+suffix)for a in ['swap','wrong']]+[('clean','same'+suffix)]
                comparisons+=[('swap27','swap24'),('wrong27','wrong24')]
            for a,b in comparisons:
                l=contrast(a,b);q['effects'][a+'-'+b]=l
                sub.append(dict(kind=kind,group=tag,x=a,y=b,contrast=l[0],lo=l[1],hi=l[2],frames=frame(x)))
            for a,b,c,w in [('pred1','zero1','mean1','wrong1'),('pred8','zero8','mean8','wrong8'),('cutPred','off8','cutMean','cutWrong')]:
                lost=~h[mask,j(b)];new=(~lost)&~h[mask,j(a)];back=lost&h[mask,j(a)]
                g=[contrast(a,k)for k in (b,c,w)]
                q['rescue'][a]=dict(damaged=int(lost.sum()),saved=int(back.sum()),new=int(new.sum()),
                    controls=[int((lost&h[mask,j(z)]).sum())for z in (c,w,'cutTrue'if b=='off8'else 'true8'if b=='zero8'else 'true1')],
                    vsDamage=g[0],vsMean=g[1],vsWrong=g[2],passed=bool(back.sum()>new.sum()and min(y[1]for y in g)>0))
                if tag=='all':
                    for i in x[lost|new]:
                        d=D[i][1]
                        events.append(dict(kind=kind,row=int(i),arm=a,original=d[0],damaged=d[j(b)],predicted=d[j(a)],mean=d[j(c)],wrong=d[j(w)]))
            parts[tag]=q
        summary[kind]=parts
        matched=np.array([i for i in ids if i+6 in D and i+12 in D])
        if len(matched):
            for subset,x in [('all',matched),('strict',matched[naturalHit[matched+6]&naturalHit[matched+12]])]:
                if not len(x):continue
                far=x+np.where(speaker[x]==0,6,12);near=x+np.where(speaker[x]==0,12,6)
                for control in ['clean','rot8']:
                    def effect(ii):return np.array([D[i][1][j(control)]-D[i][1][j('off8')]for i in ii])
                    for name,diff in [('rival',effect(x)),('neutral',effect(x+6)),('rival-neutral',effect(x)-effect(x+6)),('far-near',effect(far)-effect(near))]:
                        l=ci(diff,x)
                        ds.append(dict(kind=kind,group=subset,control=control,contrast=name,n=len(x),frames=frame(x),loss=l[0],lo=l[1],hi=l[2]))
    for k,q in [('effects',sub),('distance',ds),('scores',scores),('overlap',overlap),('events',events)]:table(k,q)
    summary.update(distance=ds,forecast=prediction(ref,pred,dict(all=ix[good],**sel)),audit=read(R/'audit.json'),units=units)
    write(R/'conclusion.json',summary)
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for i,row in enumerate(rows):
            a=dict(row,run=runID,ids=doc['seq'][i],pos=len(doc['seq'][i])-1,region=doc['reg'][i],words=words,top=ref['ids'][i].tolist(),
                logits=ref['logits'][i].tolist(),option=ref['option'][i].tolist(),lse=float(ref['lse'][i]),hit=bool(naturalHit[i]),targetZ=ref['z'][i].tolist(),
                pred={k:v[i].tolist()for k,v in pred.items()},causal=details.get(i))
            f.write(json.dumps(a,ensure_ascii=False,allow_nan=False)+'\n')
    write(release/'llama.json',dict(model=doc['model'],run=runID,parent=dict(path='../p4784/llama.json',sha=sha(base/'p4784/llama.json')),
        units=units,heads=['B15/H8','B17/H24','B17/H27'],evidence={k:sha(R/k)for k in ['seal.json','forecast_seal.json','prediction.npz','selection.json','causal_seal.json','main/done.json','causal/done.json','audit.json','conclusion.json','case_results.jsonl']}))
    print(runID,len(D),len(events))
if __name__=='__main__':main()
