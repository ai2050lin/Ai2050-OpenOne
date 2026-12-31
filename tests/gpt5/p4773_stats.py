"""P4773 case ledger, clustered contrasts and head-repair scorecard."""
from p4773_panel import *
from functools import lru_cache
from collections import Counter
import csv
M=R/'main';L=read(M/'lock.json');arms=L['arms'];j=arms.index
doc=read(R/'llama.json');tok=np.array(doc['cols'])[:,0]
rows=read(R/'rows.json');rr=rows[448:];seq=doc['seq']
run='P4773/'+sha(R/'seal.json')[:16]
task,target,form,group,slot,ans=[np.array([r[k]for r in rr])for k in ['task','target','form','group','slot','answer']]
clusters=np.array([r['group']+'-'+str(r['slot'])for r in rr])
tasks=['copy','retrieve','continue','uncued']
@lru_cache(None)
def resample(n):return np.random.default_rng(4773).multinomial(n,[1/n]*n,4000)/n
def ci(x,i):
    if not len(i):return None
    _,b=np.unique(clusters[i],return_inverse=True)
    mu=np.bincount(b,weights=x[i])/np.bincount(b)
    return [float(mu.mean()),*np.percentile(resample(len(mu))@mu,[2.5,97.5]).tolist()]
def setup():
    global a,win,m,d,ok,sw,z,g,u,idx,ix,files,tokerr,err,avg
    assert (M/'done.json').exists()
    files=[np.load(M/f'part{k}.npz')for k in range(448,2496,512)]
    a={k:np.concatenate([x[k] for x in files],axis=int(k in ['motion','gate','up','z','z30']))for k in files[0].files if k not in ['units','direct','maxerr','changed','err']}
    ix=np.array([L['units'].index(h)for h in G8])
    idx=np.arange(len(rr));tokerr=np.concatenate([v['changed']+512*k for k,v in enumerate(files)]).astype(int)
    valid=np.ones(len(rr),bool);valid[tokerr]=False;idx=idx[valid]
    right=np.array([voc.index(r['right'])for r in rr]);answer=np.array([voc.index(h)for h in ans])
    win=a['ids'][:,:,0];ok=win==tok[answer,None];sw=win!=win[:,:1]
    m=a['option'][:,:,0]-a['option'][np.arange(len(rr)),:,right];d=m[:,:1]-m;err=abs(d)
    z=a['z'][:,:,ix];g=a['gate'];u=a['up'];avg=np.array(L['fit']['average'])
def pack(i):
    v={'n':len(i),'clusters':len(set(clusters[i]))}
    v['arms']={k:dict(correct=int(ok[i,h].sum()),changes=int(sw[i,h].sum()),damage=int((ok[i,0]&~ok[i,h]).sum()),
        gain=int((~ok[i,0]&ok[i,h]).sum()),margin=float(m[i,h].mean()),error=float(err[i,h].mean()),drop=ci(d[:,h],i))for h,k in enumerate(arms)}
    v['routes']={}
    for k in ['h23','peer23','h30','peer30','joint','peerBoth','clean','kill30','kill30ctl','repair30','repair30ctl','restore30all','restore31att']:
        h=j(k)
        v['routes'][k]={str(uid):dict(gate=ci(g[h,:,p],i),up=ci(u[h,:,p],i),z=ci(z[h,:,p],i),neg=int((z[h,i,p]<0).sum()))for p,uid in enumerate(G8)}
    v['peers']={}
    for k,r in [('joint','peerBoth'),('h23','peer23'),('h30','peer30')]:
        delta=abs(z[j(k)]-z[0])-abs(z[j(r)]-z[0])
        v['peers'][k]=[ci(h,i)for h in delta.T]
    v['rescue']={}
    for k,base0,ctrl in [('repair30','joint',['repair30ctl']),('new','joint',['ctl']),('union','nine',['nineCtl']),
                     ('predict','joint',['constant','scramble','reverse']),('predictNine','nine',['nineCtl'])]:
        q=j(base0);b=j(k)
        changes={l:ci(err[:,j(l)]-err[:,b],i)for l in [base0,*ctrl]}
        saved=int((sw[i,q]&~sw[i,b]).sum());harm=int((~sw[i,q]&sw[i,b]).sum())
        v['rescue'][k]=dict(improve=changes,saved=saved,harm=harm,net=saved-harm,passMargin=bool(all(h[1]>0 for l,h in changes.items()if l!='reverse')and saved>harm))
    delta=a['z'][0,:,9:25]-a['z'][6,:,9:25];pr=a['predict']
    v['mse']=dict(pred=float(np.mean((pr[i]-delta[i])**2)),constant=float(np.mean((delta[i]-avg)**2)),zero=float(np.mean(delta[i]**2)))
    return v
def contrast(t):
    ids=[idx[(task[idx]==k)&(target[idx]==t)]for k in tasks]
    assert all(np.array_equal(slot[ids[0]],slot[i]) and np.array_equal(form[ids[0]],form[i])for i in ids)
    a0,b,c,f=ids
    assert all(np.array_equal(a0+h,ih)for h,ih in enumerate(ids))
    both=a0[ok[a0,0]&ok[b,0]];three=a0[ok[a0,0]&ok[b,0]&ok[c,0]]
    result=dict(n=len(a0),both=len(both),three=len(three),all4=int(ok[three+3,0].sum()),
               byForm=[[int(ok[i[form[i]==h],0].sum())for h in range(2)]for i in ids])
    for key,i in [('full',a0),('bothOnly',both),('triple',three)]:
        delta=z[0]-np.roll(z[0],-1,axis=0)
        result[key]=dict(gate=[ci(x-np.roll(x,-1),i)for x in g[0].T],up=[ci(x-np.roll(x,-1),i)for x in u[0].T],
            z=[ci(x,i)for x in delta.T],excess=ci(abs(delta[:,0])-abs(delta[:,1]),i),
            meanZ=[z[0,i+offset].mean(0).tolist()for offset in [0,1,2,3]]if len(i)else None)
    result['passed']=bool(len(both)>len(a0)/2 and result['full']['z'][0][2]<0 and result['full']['excess'][1]>0)
    return result
def ledger():
    with (R/'case_results.jsonl').open('w',encoding='utf8')as fp:
        for n,r in enumerate(rows):
            b=0 if n<448 else 448+512*((n-448)//512);k=n-b
            if k==0:p=np.load(M/f'part{b}.npz')
            ids=p['natural_ids'][k].tolist()
            item=dict(**r,ids=seq[n],file=f'main/part{b}.npz',index=k,top=ids,logits=p['natural_logits'][k].tolist(),run=run,hit=ids[0]==tok[voc.index(r['answer'])].item())
            if b:
                i=n-448;item.update(winners=win[i].tolist(),correct=ok[i].tolist(),margin=m[i].tolist(),excluded=bool(i in tokerr))
            fp.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
def compute():
    setup();ledger()
    sets={t+'_'+k:idx[(target[idx]==t)&(task[idx]==k)]for t in ['country','city']for k in tasks}
    ii=idx[task[idx]=='replay'];assert len(ii)==768
    sets.update(replay=ii,replayCopy=ii[ans[ii]=='country'],replayTopic=ii[ans[ii]!='country'])
    v={k:pack(i)for k,i in sets.items()}
    b=ii[::2];pairs={k:int((ok[b,h]&ok[b+1,h]).sum())for h,k in enumerate(arms)}
    summary=dict(run=run,arms=arms,excluded=tokerr.tolist(),panels=v,contrasts={t:contrast(t)for t in ['country','city']},oldPairs=pairs)
    write(R/'conclusion.json',summary)
    for k,s0 in v.items():
        print(k,s0['arms']['clean']['correct'],np.round([a['z'][0]for a in s0['routes']['clean'].values()],3),
              [k for k,w in s0['rescue'].items()if w['passMargin']])
    print(pairs)
if __name__=='__main__':compute()
