"""Frozen tests. Cluster uncertainty by sentence pair, never by individual prompt."""
from p4775_panel import *
import csv
M=R/'run2'
rows=read(R/'rows.json');d=read(R/'llama.json');tokens=np.array(d['cols'])[:,0]
first=768;rr=rows[first:];n=len(rr);a=np.arange(n)
family,slot,mode,choice,order,role=[np.array([r[key] for r in rr])for key in ('family','slot','mode','pick','order','role')]
run='P4775/'+sha(R/'seal.json')[:16]
music=choice==order
answer=np.where(music,2,np.where(family=='rock',4,3))
boots=np.random.default_rng(4775).multinomial(48,np.full(48,1/48),4000)/48
def ci(x,i):
    t=x[i].reshape(48,-1).mean(1,dtype=float)
    assert np.array_equal(slot[i].reshape(48,-1)[:,0],np.arange(48))
    return [float(t.mean()),*np.percentile(boots@t,[2.5,97.5]).tolist()]
def setup():
    global L,arms,j,W,ok,m,err,change,buff,allpack,off
    L=read(M/'lock.json');arms=L['arms'];j=arms.index
    allpack=[np.load(M/f'part{h}.npz')for h in range(first,len(rows),384)]
    def join(k,axis=0):return np.concatenate([p[k]for p in allpack],axis=axis)
    W=join('ids')[:,:,0];ok=W==tokens[answer,None]
    change=W!=W[:,:1];scores=join('option')
    m=(scores[:,:,2]-scores[a,:,np.where(family=='rock',4,3)])*np.where(music,1.,-1.)[:,None]
    err=abs(m-m[:,:1])
    buff={k:join(k,1).transpose(1,0,2)for k in ['gate','up','z','qedge','edge']}
    for k in ['trace','preRMS']+[l+key for l in ['21','28']for key in ['mass','project','branches','Q']]:
        buff[k]=join(k)
    off=~np.isin(mode,['plain','trap'])
def rescue(b,h,i,against=None):
    k=j(b);q=j(h)
    c=ci(err[:,k]-err[:,q],i)
    saved=int((change[i,k]&~change[i,q]).sum());harm=int((~change[i,k]&change[i,q]).sum())
    other=ci(err[:,j(against)]-err[:,q],i) if against else None
    return dict(improvement=c,saved=saved,new=harm,netCorrect=int(ok[i,q].sum()-ok[i,k].sum()),vsWrong=other,
            passed=bool(c[1]>0 and saved>harm and (not other or other[1]>0)))
def summary(i):
    im=i[music[i]]
    assert len(i)==384 and np.all(music[im^1]==False)
    hits=ok[im]&ok[im^1]
    z=dict(n=len(i),pairs=len(im),eligible=bool(hits[:,0].mean()>.5),byOrder=[int(hits[order[im]==r,0].sum())for r in [0,1]],
           byRole=[int(hits[role[im]==r,0].sum())for r in [0,1]],arms={},heads={},rescue={})
    gaps={k:buff[k][:,:,0]-buff[k][a^1,:,0] for k in ['gate','up','z']}
    for k,name in enumerate(arms):
        if not off[i[0]] and name in ['transfer','wrong','21otherQ','21wrongQ','28otherQ','28wrongQ']:continue
        z['arms'][name]=dict(hits=int(ok[i,k].sum()),both=int(hits[:,k].sum()),all8=int(hits[:,k].reshape(48,4).all(1).sum()),
             flips=int(change[i,k].sum()),lost=int((ok[i,0]&~ok[i,k]).sum()),gain=int((~ok[i,0]&ok[i,k]).sum()),
             margin=ci(m[:,k],i),loss=ci(m[:,0]-m[:,k],i),absError=ci(err[:,k],i),**{t:ci(x[:,k],im)for t,x in gaps.items()})
    for l in ['21','28']:
        h,peer=L['heads'][l];k=j(l+'cut');p=j(l+'peer')
        mass=buff[l+'mass']
        x=ci((mass[:,h,2]-mass[:,h,3])*(1-2*choice),i)
        u=gaps['up'];r=ci(m[:,p]-m[:,k],i);s=ci(u[:,k]-u[:,p],im)
        loss=z['arms'][l+'cut']['loss']
        z['heads'][l]=dict(selectedMass=x,marginOverPeer=r,upOverPeer=s,passCell=bool(z['eligible'] and r[1]>0 and s[1]>0 and loss[1]>0 and z['arms']['clean']['up'][0]<0 and abs(z['arms'][l+'cut']['up'][0])<abs(z['arms'][l+'peer']['up'][0])))
        for name,keys in [('qByScene',['qkv','q','kv']),('qBySuffix',['qSuffix','q','suffix']),('kByV',['kv','k','v'])]:
            x,y,w=[j(l+c)for c in keys]
            z['heads'][l][name]=ci(m[:,x]-m[:,y]-m[:,w]+m[:,0],i)
        if off[i[0]]:z['heads'][l]['correctQueryAdvantage']=ci(err[:,j(l+'wrongQ')]-err[:,j(l+'otherQ')],i)
    for key in ['restore28','restoreQ28']:z['rescue'][key]=rescue('21cut',key,i)
    for key in ['restore21cache','restore28cache','restoreBothCache']:z['rescue'][key]=rescue('cache',key,i)
    if off[i[0]]:z['rescue']['transfer']=rescue('cache','transfer',i,'wrong')
    z['stateByCache']=ci(m[:,j('both')]-m[:,j('state')]-m[:,j('cache')]+m[:,0],i)
    z['headInteraction']=ci(m[:,j('joint')]-m[:,j('21cut')]-m[:,j('28cut')]+m[:,0],i)
    z['edge']={k:ci(np.linalg.norm(buff[k][:,1]-buff[k][:,0],axis=1)/np.linalg.norm(buff[k][:,0],axis=1),i)for k in ['qedge','edge']}
    return z
def ledger():
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for h in range(0,len(rows),384):
            with np.load(M/f'part{h}.npz')as p:ids=p['orig_ids'];lg=p['orig_logits']
            for k in range(384):
                l=h+k;r=rows[l];x=dict(**r,run=run,ids=d['seq'][l],file=f'run2/part{h}.npz',index=k,top=ids[k].tolist(),logits=lg[k].tolist(),hit=bool(ids[k,0]==tokens[words.index(r['answer'])]))
                if l>=first:
                    x.update(winners=W[l-first].tolist(),correct=ok[l-first].tolist(),margins=m[l-first].tolist())
                f.write(json.dumps(x,allow_nan=False)+'\n')
def main():
    assert (M/'done.json').exists();setup();check_write(R,1<<30)
    results={}
    for fam in ['country','rock']:
        results[fam]={}
        for form in modes:
            i=a[(family==fam)&(mode==form)]
            z=summary(i);results[fam][form]=z;b=z['arms']['clean']
            print(fam,form,b['both'],b['all8'],round(b['up'][0],2),[k for k,v in z['heads'].items()if v['passCell']],[k for k,v in z['rescue'].items()if v['passed']])
    ledger()
    write(R/'conclusion.json',dict(run=run,heads=L['heads'],arms=arms,results=results,passPath={k:all(results[f][c]['heads'][k]['passCell']for f in results for c in ['letter','alias'])for k in ['21','28']}))
if __name__=='__main__':main()
