"""Paired contrasts on held sentence pairs, preserving the fixed history and full-vocabulary winner."""
from p4771_lookup import *
from functools import lru_cache
import csv
rows=read(R/'rows.json');doc=read(R/'llama.json')
tok=np.array(doc['cols'])[:,0];rr=rows[512:]
domain,pair,task,side,rev=[np.array([r[k]for r in rr])for k in ['domain','pair','task','side','rev']]
expected=np.array([voc.index(r['answer']) for r in rr])
ix=np.arange(len(rr));ti=np.array([voc.index(r['target'])for r in rr]);fo=np.array([voc.index(r['options'][1])for r in rr])
cloze=np.isin(task,['neutral','quote','choice'])
@lru_cache(None)
def resample(n):return np.random.default_rng(4771).multinomial(n,[1/n]*n,4000)/n
def ci(x,i):
    _,group=np.unique(pair[i],return_inverse=True)
    mu=np.bincount(group,weights=np.asarray(x)[i])/np.bincount(group)
    return [float(mu.mean()),*np.percentile(resample(len(mu))@mu,[2.5,97.5]).tolist()]
def setup():
    global a,y,g,u,z,win,ok,m,d,lock,j,arms,pr,at,run
    assert (M/'done.json').exists()
    lock=read(M/'lock.json');arms=lock['arms'];j=arms.index
    files=[np.load(M/f'part{n}.npz')for n in range(512,2560,512)]
    assert not any(len(p['changed'])for p in files)
    a={k:np.concatenate([p[k]for p in files],axis=int(k.startswith('branch')))for k in files[0].files if k not in ['err','maxerr','changed','units','direct']}
    at=[files[0]['units'].tolist().index(t)for t in G8]
    g=a['branchGate'].transpose(1,0,2);u=a['branchUp'].transpose(1,0,2);z=a['branchZ'].transpose(1,0,2)[:,:,at]
    y=a['option'];win=a['ids'][:,:,0];ok=win==tok[expected,None]
    m=y[ix,:,ti]-y[ix,:,fo]
    for k in range(4):
        i=ix[(~cloze)&(domain==types[k])];cols=[5,6,7,8];ref=cols.pop(k)
        m[i]=y[i,:,ref]-y[i][:,:,cols].max(2)
    d=m[:,:1]-m;pr=a['proj']/a['preRMS'][:,None]
    run='P4771/llama/'+sha(R/'seal.json')[:16]
def cell(i):
    return dict(n=len(i),eligible=bool(ok[i,0].mean()>.5),margin=ci(m[:,0],i),
      correct={k:int(ok[i,jj].sum())for jj,k in enumerate(arms)},flips={k:int((win[i,jj]!=win[i,0]).sum())for jj,k in enumerate(arms)},
      drop={k:ci(d[:,jj],i)for jj,k in enumerate(arms)},units={str(uid):{k:dict(mean=ci(x[:,0,h],i),negative=int((x[i,0,h]<0).sum()))for k,x in [('gate',g),('up',u),('z',z)]}for h,uid in enumerate(G8)})
def path(i,label):
    v=j(label);r=j(label+'Restore');c=j(label+'Control')
    err=abs(d)
    def move(k):return np.linalg.norm(z[:,j(k)]-z[:,0],axis=1)
    rec=dict(move=ci(move(label),i),vsPeer=ci(move(label)-move(label+'Peer'),i)if label!='both'else None,
         improve={mode:ci(err[:,v]-err[:,j(label+mode)],i)for mode in ['Gate','Up','Restore','Control','Only11873','Only1978']},vsControl=ci(err[:,c]-err[:,r],i),
         net=int((win[i,v]!=win[i,0]).sum()-(win[i,r]!=win[i,0]).sum()),
         recovered=int((ok[i,0]&~ok[i,v]&ok[i,r]).sum()),lost=int((ok[i,0]&ok[i,v]&~ok[i,r]).sum()),
         changed={str(uid):{k:ci(abs(x[:,v,h]-x[:,0,h]),i)for k,x in [('gate',g),('up',u),('z',z)]}for h,uid in enumerate(G8)})
    rec['passed']=bool(rec['vsPeer']and rec['vsPeer'][1]>0 and rec['improve']['Restore'][1]>0 and rec['vsControl'][1]>0 and rec['net']>0)
    return rec
def compare(i,b,t):
    n=ix[(task==b)&i];q=ix[(task==t)&i]
    assert (pair[n]==pair[q]).all()and(side[n]==side[q]).all()and(rev[n]==rev[q]).all()
    def delta(x):
        v=np.zeros(len(ix));v[q]=x[q]-x[n];return ci(v,q)
    return {str(h):{k:delta(v[:,0,a])for k,v in [('gate',g),('up',u),('z',z)]}for a,h in enumerate(G8)}
def main():
    setup()
    out={}
    for k,dom in enumerate(types):
        cond=domain==dom;uid='1978'if k==3 else '11873'
        o=out[dom]=dict(cells={},contrasts={},paths={})
        for name in ['neutral','quote','choice','context','alternate']:
            mask=cond&(task==name)
            for h in ([0,1] if name in ['neutral','quote','choice']else [0]):
                i=ix[mask&(side==h)]
                q=o['cells'][name+str(h)]=cell(i)
                v=q['units'][uid]
                print(dom,name,h,*[q['correct'][key]for key in ['clean','u'+uid,'union','back']],*[round(x,3)for x in [v['gate']['mean'][0],v['up']['mean'][0],v['z']['mean'][0],q['drop']['u'+uid][0]]],q['flips']['u'+uid])
            o['paths'][name]={lab:path(ix[mask],lab)for lab in ['name','choice','both']}
        for b,t in [('neutral','quote'),('quote','choice'),('neutral','choice'),('alternate','context')]:
            o['contrasts'][t+'-'+b]=compare(cond,b,t)
        print(dom,'Up',[(name,np.round(v[uid]['up'],3).tolist())for name,v in o['contrasts'].items()])
        for label,p in o['paths']['choice'].items():
            print(label,round(p['move'][0],3),round(p['improve']['Restore'][0],3),p['net'],p['passed'])
        o['qualified']=all(o['cells']['choice'+str(h)]['eligible']for h in [0,1])
    write(R/'conclusion.json',dict(run=run,scope='English prompt terminal colon, next token, Llama only',arms=arms,byDomain=out))
    with (R/'case_results.jsonl').open('w',encoding='utf8') as fp:
        for row,r in enumerate(rows):
            k=row%512
            if not k:p=np.load(M/f'part{row-k}.npz')
            top=p['natural_ids'][k].tolist()
            v=dict(run=run,row=row,**r,ids=doc['seq'][row],reg=doc['reg'][row],file=f'main/part{row-k}.npz',index=k,top=top,greedyCorrect=top[0]==int(tok[voc.index(r['answer'])]))
            if row>=512:
                i=row-512;v.update(winners=win[i].tolist(),correct=ok[i].tolist(),margin=m[i].tolist())
            fp.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':main()
