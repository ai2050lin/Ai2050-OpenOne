"""Frozen contrasts and full-vocabulary rescue accounting for P4774."""
from p4774_panel import *
from functools import lru_cache
import csv
M=R/'main';rows=read(R/'rows.json');doc=read(R/'llama.json');seq=doc['seq'];tok=np.array(doc['cols'])[:,0]
run='P4774/'+sha(R/'seal.json')[:16]
rr=rows[256:];N=len(rr);ix=np.arange(N)
fam,mode,sem,word,opt,task,ans,slot=[np.array([r[k]for r in rr])for k in ['family','mode','semantic','word','option','task','answer','slot']]
length=np.array(list(map(len,seq[256:])))
cluster=slot+100*(fam=='rock')
@lru_cache(None)
def resample(n):return np.random.default_rng(4774).multinomial(n,[1/n]*n,4000)/n
def ci(x,i):
    if not len(i):return None
    _,b=np.unique(cluster[i],return_inverse=True)
    q=np.bincount(b,weights=x[i])/np.bincount(b)
    return [float(q.mean()),*np.percentile(resample(len(q))@q,[2.5,97.5]).tolist()]
def setup():
    global L,arms,j,files,a,win,ok,m,d,err,sw,lead,g,u,z,bad,right,used
    L=read(M/'lock.json');arms=L['arms'];j=arms.index
    files=[np.load(M/f'part{k}.npz')for k in range(256,2560,384)]
    keys=['ids','logits','option','rms','gate','up','z','proj','preRMS','predold','predall','predcut']
    a={k:np.concatenate([x[k]for x in files],axis=int(k in ['gate','up','z']))for k in keys}
    bad=np.concatenate([x['changed']+384*h for h,x in enumerate(files)]).astype(int)
    assert len(bad)==0,'Inspect unpaired cells before computing'
    win=a['ids'][:,:,0];ok=win==tok[[words.index(t)for t in ans],None]
    sw=win!=win[:,:1];right=(fam=='rock').astype(int)
    m=a['option'][ix,:,right]-a['option'][:,:,2];d=m[:,:1]-m;err=abs(d)
    lead=a['logits'][:,0,0]-a['logits'][:,0,1]
    used=[units.index(k)for k in anchor]
    g,u,z=[a[k][:,:,used] for k in ['gate','up','z']]
def summarize(i):
    h=i[task[i]==0]
    return dict(n=len(i),pairs=len(h),both=int((ok[h,0]&ok[h+1,0]).sum()),correct=int(ok[i,0].sum()),
       eligible=bool((ok[h,0]&ok[h+1,0]).sum()>len(h)/2),word=int(ok[h,0].sum()),topic=int(ok[h+1,0].sum()),
       negativeUp=int((u[0,i,0]<0).sum()),meanUp=float(u[0,i,0].mean()),meanGate=float(g[0,i,0].mean()),meanZ=float(z[0,i,0].mean()))
def delta(i,offset):
    assert (cluster[i]==cluster[i+offset]).all()
    h=i[(win[i,0]==win[i+offset,0])&(abs(lead[i]-lead[i+offset])<=.5)]
    eq=i[length[i]==length[i+offset]]
    def diff(x):return x[np.arange(N)^offset]-x
    return dict(n=len(i),matched=len(h),equal=len(eq),equalUp=ci(diff(u[0,:,0]),eq),matchedUp=ci(diff(u[0,:,0]),h),
       gate=ci(diff(g[0,:,0]),i),up=ci(diff(u[0,:,0]),i),z=ci(diff(z[0,:,0]),i),margin=ci(diff(m[:,0]),i),
       upByTask=[ci(diff(u[0,:,0]),i[task[i]==k])for k in [0,1]],head={lbl:{key:ci(diff(y[j(lbl),:,0]),i) for key,y in [('up',u),('gate',g)]}for lbl in arms[:11]})
def head(i):
    r=delta(i,8)
    for key,y in [('up',u),('gate',g)]:
        v=y[:,:,0]-y[:,ix^8,0]
        r[key+'Paths']={k:ci(v[0]-v[j(k)],i)for k in arms[2:11]}
        r[key+'VsPeer']=ci(v[3]-v[2],i)
        r[key+'VsOldPeer']=ci(v[9]-v[8],i)
    r['passUp']=bool(r['up'][2]<0 and r['upPaths']['cut'][1]>0 and r['upVsPeer'][1]>0)
    return r
def arm_scores(i):
    return {k:dict(hit=int(ok[i,h].sum()),flips=int(sw[i,h].sum()),lost=int((ok[i,0]&~ok[i,h]).sum()),gain=int((~ok[i,0]&ok[i,h]).sum()),
                   mae=float(err[i,h].mean()),d=float(d[i,h].mean()))for h,k in enumerate(arms)}
def resc(i,name):
    h=j(name);o={}
    for k,bases in [('one',['control']),('three',['one','two']),('pred',['mean','reverse']),('gate',[]),('up',[])]:
        q=j(name+'_'+k);scores={v:ci(err[:,j(v)]-err[:,q],i)for v in [name]+[name+'_'+b for b in bases]}
        saved=int((sw[i,h]&~sw[i,q]).sum());harm=int((~sw[i,h]&sw[i,q]).sum())
        o[k]=dict(ci=scores,saved=saved,harm=harm,passJoint=bool(all(r[1]>0 for r in scores.values()) and saved>harm))
    return o
def assay(i):
    o=summarize(i);o['scores']=arm_scores(i)
    o['rescue']={k:resc(i,k)for k in ['cut','old','all']}
    o['interaction']=ci(d[:,j('off7')]-d[:,j('off1')]-d[:,j('off2')]-d[:,j('off4')],i)
    o['synergyOnly']=int((sw[i,j('off7')]&~sw[i,j('off1')]&~sw[i,j('off2')]&~sw[i,j('off4')]).sum())
    o['cancelled']=int((~sw[i,j('off7')]&(sw[i,j('off1')]|sw[i,j('off2')]|sw[i,j('off4')])).sum())
    return o
def main():
    setup();result={}
    for focus in ['country','rock']:
        data=result[focus]={};base=(fam==focus)&(mode=='tag');near=(fam==focus)&(mode=='near')
        no=ix[base&(sem==0)&(opt==0)&(word==0)]
        data['semantic']=head(no)
        data['conditions']={};data['deltas']={};data['sets']={}
        for key,b in [('non',base&(sem==0)),('music',base&(sem==1)),('near',near)]:
            data['sets'][key]=assay(ix[b])
            for w0 in range(2):
                for opt0 in range(2):
                    ii=ix[b&(word==w0)&(opt==opt0)]
                    data['conditions'][key+str(w0)+str(opt0)]=summarize(ii)
            data['deltas'][key]={k:delta(ix[b&(x==0)],step)for k,x,step in [('word',word,4),('option',opt,2)]}
        print(focus,'semantic',np.round(data['semantic']['up'],3),'matched length',data['semantic']['equal'],data['semantic']['passUp'])
        print('pairs',[(k,v['both'])for k,v in data['conditions'].items()])
        for key,q in data['sets'].items():
            print(key,[(k,q['scores'][k]['flips'])for k in ['off1','off2','off4','off7','ctl7','cut','old','all']],
                  [(h,k)for h,v in q['rescue'].items()for k,w in v.items()if w['passJoint']])
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for n,r in enumerate(rows):
            b=0 if n<256 else 256+(n-256)//384*384;k=n-b
            if k==0:p=np.load(M/f'part{b}.npz')
            v=dict(**r,run=run,ids=seq[n],file=f'main/part{b}.npz',index=k,top=p['orig_ids'][k].tolist(),logits=p['orig_logits'][k].tolist())
            v['hit']=v['top'][0]==int(tok[words.index(r['answer'])])
            if b:v.update(winners=win[n-256].tolist(),correct=ok[n-256].tolist(),margins=m[n-256].tolist())
            f.write(json.dumps(v,allow_nan=False)+'\n')
    write(R/'conclusion.json',dict(run=run,arms=arms,head=L['head'],results=result,excluded=bad.tolist()))
if __name__=='__main__':main()
