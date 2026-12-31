"""P4776: paired prompt and role-cluster inference. No reselection."""
from p4776_panel import *
import csv
rows=read(R/'rows.json');doc=read(R/'llama.json');tokens=np.array(doc['cols'])[:,0]
run='P4776/'+sha(R/'seal.json')[:16]
n=2304;a=np.arange(n);rr=rows[384:]
slot,group,mode,pos,label,role,target=[np.array([z[k]for z in rr])for k in ['slot','rolepair','mode','pos','label','role','target']]
other=np.where(slot%2,2,1);answer=np.where(target==0,0,other)
weights={k:np.random.default_rng(4776).multinomial(k,np.full(k,1/k),4000)/k for k in [12,48]}
def ci(x,i,rolewise=False):
    ix=group[i] if rolewise else slot[i];v,b=np.unique(ix,return_inverse=True)
    m=np.bincount(b,weights=x[i])/np.bincount(b)
    return [float(m.mean()),*np.percentile(weights[len(v)]@m,[2.5,97.5]).tolist()]
def setup():
    global files,L,j,arms,win,ok,changed,m,err,projection,drift,u,g,z
    L=read(M/'lock.json');arms=L['arms'];j=arms.index
    files=[np.load(M/f'part{i}.npz')for i in range(384,2688,384)]
    win=join('ids')[:,:,0];ok=win==tokens[answer,None]
    changed=win!=win[:,:1];scores=join('option')
    m=(scores[:,:,0]-scores[a,:,other])*np.where(target, -1.,1.)[:,None]
    err=abs(m-m[:,:1])
    drift=join('20drift',1).transpose(1,0,2);projection=drift[:,:,1]/drift[:,:,2].clip(1.e-12)
    u,g,z=[join(key,1).transpose(1,0,2)for key in ['up','gate','z']]
def join(key,axis=0):return np.concatenate([p[key]for p in files],axis=axis)
def metrics(i):
    left=i[pos[i]==0];music=i[target[i]==0]
    both=ok[left]&ok[left^1]
    res=dict(n=len(i),doubleN=len(left),eligible=bool(both[:,0].mean()>.5),arms={},paths={},rescue={},mismatch={})
    for k,key in enumerate(arms):
        res['arms'][key]=dict(hit=int(ok[i,k].sum()),both=int(both[:,k].sum()),all16=int(both[:,k].reshape(48,8).all(1).sum()),
            flips=int(changed[i,k].sum()),lost=int((ok[i,0]&~ok[i,k]).sum()),gained=int((~ok[i,0]&ok[i,k]).sum()),
            gap=ci(m[:,k],i),loss=ci(m[:,0]-m[:,k],i),error=ci(err[:,k],i),upGap=ci(u[:,k,0]-u[a^1,k,0],music),
            projection=ci(projection[:,k],i) if key!='state21' else None)
    for key in ['H','M','HM']:
        k=j('off'+key);p=j('peer'+key)
        d=m[:,p]-m[:,k];r=projection[:,k]-projection[:,p]
        e=res['arms']['off'+key];c=ci(d,i);t=ci(r,i)
        res['paths'][key]=dict(lossVsPeer=c,hsVsPeer=t,rolesLoss=ci(d,i,True),rolesHs=ci(r,i,True),
             specific=bool(res['eligible']and c[1]>0 and t[1]>0 and e['loss'][1]>0),netLost=e['lost']-e['gained'])
    for name in ['otherPos','otherLabel','otherRole','otherAnswer','wrong']:
        d=err[:,j(name)]-err[:,j('other')]
        res['mismatch'][name]=dict(excess=ci(d,i),roles=ci(d,i,True),signedDrop=ci(m[:,j('other')]-m[:,j(name)],i))
    for key in ['restoreH','restoreM','restoreHM','other','state14H','state14M','state14HM','state14Other']:
        base='state14' if key.startswith('state14') else 'reverseHM'
        tests=[base]+(['wrong']if key=='other'else ['state14Wrong','state14Peer']if key=='state14Other' else [])
        k=j(key);p=j(base)
        gain={b:ci(err[:,j(b)]-err[:,k],i)for b in tests}
        save=int((changed[i,p]&~changed[i,k]).sum());loss=int((~changed[i,p]&changed[i,k]).sum())
        net=int(ok[i,k].sum()-ok[i,p].sum())
        res['rescue'][key]=dict(over=gain,roles=ci(err[:,p]-err[:,k],i,True),saved=save,lost=loss,netCorrect=net,
             raw=bool(all(v[1]>0 for v in gain.values())and net>0 and save>loss))
    res['byTopic']={}
    for name,parity in [('food',0),('sport',1)]:
        h=left[slot[left]%2==parity]
        res['byTopic'][name]=dict(n=len(h),both=int((ok[h,0]&ok[h^1,0]).sum()))
    res['roleGroups']={str(k):int((ok[h,0]&ok[h^1,0]).sum()) for k in np.unique(group) for h in [left[group[left]==k]]}
    return res
def ledger():
    with (R/'case_results.jsonl').open('w',encoding='utf8')as stream:
        for h in range(0,2688,384):
            with np.load(M/f'part{h}.npz')as p:ids=p['orig_ids'];log=p['orig_logits']
            for k in range(384):
                r=rows[h+k];i=h+k-384
                v=dict(**r,run=run,seq=doc['seq'][h+k],file=f'main/part{h}.npz',index=k,top=ids[k].tolist(),logits=log[k].tolist(),
                    hit=bool(ids[k,0]==tokens[words.index(r['answer'])]))
                if h:v.update(winners=win[i].tolist(),correct=ok[i].tolist(),margins=m[i].tolist())
                stream.write(json.dumps(v,allow_nan=False)+'\n')
def main():
    assert (M/'done.json').exists();setup()
    out={f:metrics(a[mode==f])for f in forms}
    for f,res in out.items():
        for k,r in res['rescue'].items():
            r['qualified']=bool(res['eligible'] and r['raw'] and (k not in ['other','state14Other']or out['role'if f=='letter'else 'letter']['eligible']))
        print(f,res['arms']['clean']['both'],[k for k,v in res['paths'].items()if v['specific']],[k for k,v in res['rescue'].items()if v['qualified']])
    write(R/'conclusion.json',dict(run=run,arms=arms,results=out));ledger()
if __name__=='__main__':main()
