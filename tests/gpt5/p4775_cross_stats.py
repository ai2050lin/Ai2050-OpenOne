"""Stats and native trace of cross-expression rescue. No selection by outcomes."""
from p4775_stats import *
T=R/'cross';arms=['clean','damage','same','opposite','difference','reverse','other','noop']
def runstats():
    for key,h in read(T/'done.json').items():assert sha(T/key)==h
    f=[np.load(T/f'part{i}.npz')for i in range(0,1152,288)]
    def load(k,axis=0):return np.concatenate([p[k] for p in f],axis=axis)
    inp=read(R/'transfer_input.json');r=inp['rows']
    w=load('ids')[:,:,0];y=load('option')
    assert np.array_equal(w[:,0],w[:,-1])
    gate,up,z=[load(k,1).transpose(1,0,2) for k in ['gate','up','z']]
    assert abs(gate/(1+np.exp(-gate))*up-z).max()<.001
    hs=load('hs21');A=load('h21',1).transpose(1,0,2);B=load('h28',1).transpose(1,0,2)
    # The only different prefix token lies immediately before the final colon.
    fam,form,answer,order,pick,cluster=[np.array([x[k] for x in r])for k in ['family','mode','answer','order','pick','slot']]
    sel=order==pick;idx=np.arange(len(r))
    alt=idx//6*6+np.array([4,5,0,1,0,1])[idx%6]
    other=(idx//288)*288+(idx%288+12)%288
    assert (sel[alt]==sel).all() and (form[alt]!=form).all()and (sel[other]==sel).all() and (cluster[other]!=cluster).all() and (form[alt[other]]==form[alt]).all()
    margin=(y[:,:,2]-y[idx,:,np.where(fam=='country',3,4)])*np.where(sel,1.,-1.)[:,None]
    target=np.where(sel,2,np.where(fam=='country',3,4))
    hit=w==tokens[target,None];change=w!=w[:,0,None];err=abs(margin-margin[:,0,None])
    def ci(x,i):
        assert np.array_equal(cluster[i].reshape(48,-1),np.broadcast_to(np.arange(48)[:,None],(48,len(i)//48)))
        mu=x[i].reshape(48,-1).mean(1,dtype=float)
        return [float(mu.mean()),*np.percentile(boots@mu,[2.5,97.5]).tolist()]
    def sim(x,i):
        u=x-x[idx^1];v=u[alt];a=u[alt[other]]
        def cosine(p,q):return (p*q).sum(-1)/(np.linalg.norm(p,axis=1)*np.linalg.norm(q,axis=1)).clip(1e-10)
        return dict(within=ci(cosine(u,v),i),across=ci(cosine(u,a),i),advantage=ci(cosine(u,v)-cosine(u,a),i))
    def table(i):
        initial=i[sel[i]]
        out={}
        for k,name in enumerate(arms):
            rev=3 if k==2 else 5
            saved=int((change[i,1]&~change[i,k]).sum());lost=int((~change[i,1]&change[i,k]).sum())
            row=dict(hit=int(hit[i,k].sum()),both=int((hit[initial,k]&hit[initial^1,k]).sum()),saved=saved,lost=lost,deltaCorrect=int(hit[i,k].sum()-hit[i,1].sum()))
            if len(i)==192:
                row.update(gain=ci(err[:,1]-err[:,k],i),versusReverse=ci(err[:,rev]-err[:,k],i),versusOther=ci(err[:,6]-err[:,k],i),
                    margin=ci(margin[:,k],i),mae=ci(err[:,k],i),upGap=ci(up[:,k,0]-up[idx^1,k,0],initial))
                for layer,x in [('B21',A),('B28',B)]:
                    row[layer+'change']=ci(np.linalg.norm(x[:,k]-x[:,0],axis=1),i)
            out[name]=row
        return out
    out={}
    for family in ('country','rock'):
        part=out[family]={}
        for key in ('letter','literal','alias'):
            i=idx[(fam==family)&(form==key)]
            common=i[hit[i,0]&hit[i^1,0]&hit[alt[i],0]&hit[alt[i]^1,0]]
            tab=table(i)
            obj=part[key]=dict(all=tab,nCommon=len(common),common=table(common),eligible=tab['clean']['both']>48,
                    similarities={k:sim(v,i) for k,v in [('hs21',hs),('H15',A[:,0]),('H0',B[:,0])]})
            for name in ['same','difference']:
                e=tab[name]
                e['passRaw']=bool(e['gain'][1]>0 and e['versusReverse'][1]>0 and e['saved']>e['lost'])
            print(family,key,len(common),[(k,v['both'],v['hit'])for k,v in tab.items()])
        for key,obj in part.items():
            source='alias' if key=='letter' else 'letter'
            for op in ['same','difference']:
                obj['all'][op]['passQualified']=bool(obj['eligible']and part[source]['eligible']and obj['all'][op]['passRaw'])
    with (R/'cross_case_results.jsonl').open('w',encoding='utf8')as ledger:
        top,log=load('ids'),load('logits')
        for i,x in enumerate(r):
            item=dict(**x,run=run+'/cross',ids=inp['seq'][i],otherForm=int(alt[i]),otherPair=int(alt[other[i]]),file=f'cross/part{i//288*288}.npz',index=i%288,
                top=top[i,0].tolist(),logits=log[i,0].tolist(),winners=w[i].tolist(),correct=hit[i].tolist(),margins=margin[i].tolist())
            ledger.write(json.dumps(item,allow_nan=False)+'\n')
    write(R/'cross_conclusion.json',dict(run=run+'/cross',arms=arms,results=out,drift=max(float(x['drift'])for x in f)))
if __name__=='__main__':runstats()
