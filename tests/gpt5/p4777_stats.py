"""P4777. Inference clusters are sentence pairs, not repeated prompt variants."""
from p4777_panel import *
import json,csv
M=R/'main3'
def part(i):return (M if i else R/'main2')/f'part{i}.npz'
run='P4777/'+sha(R/'seal.json')[:16]
rows=read(R/'rows.json');doc=read(R/'llama.json')
a=np.arange(len(rows))
slot,mapping,mode,pos,topic,flip,rolepair=[np.array([r[k]for r in rows])for k in ('slot','mapping','mode','pos','topic','flip','rolepair')]
idx=np.array([words.index(r['answer'])for r in rows]);tokens=np.array(doc['cols'])[:,0]
arms=list(read(M/'arms.json'));j=arms.index
names2=['letter','role']
weights={}
def ci(x,i,groups=False):
    if not len(i):return [None,None,None]
    g=rolepair if groups else slot
    v,inv=np.unique(g[i],return_inverse=True);n=len(v)
    if n not in weights:weights[n]=np.random.default_rng(4777).multinomial(n,np.full(n,1/n),5000)/n
    y=np.bincount(inv,weights=x[i])/np.bincount(inv)
    return [float(y.mean()),*np.percentile(weights[n]@y,[2.5,97.5]).tolist()]
def load_data():
    global files,ids,opts,m,err,hit,still,donor,common
    files=[np.load(part(i))for i in range(0,len(rows),384)]
    ids=join('ids')[:,:,0];opts=join('option');donor=join('source',1).T
    m=opts[a,:,idx]-opts[a,:,idx^1]
    hit=ids==tokens[idx,None];still=ids==ids[:,:1];err=abs(m-m[:,:1])
    common=hit[:,0].reshape(-1,3,2,2,2)[:,:2].all((1,3,4))
    common=common[slot,flip]
def join(k,axis=0):return np.concatenate([p[k]for p in files],axis=axis)
def difference(i,key,content=False):
    left,right,up,down=[m[:,j(key+k)]for k in ['00','01','10'+('content' if content else ''),'11'+('content' if content else '')]]
    return dict(topic=ci((left+right-up-down)/2,i),code=ci((left+up-right-down)/2,i),adv=ci(right-up,i),
      roleAdv=ci(right-up,i,True),mappingInteraction=ci((left+down-right-up)/2,i),
      accuracyDiff=int(hit[i,j(key+'01')].sum()-hit[i,j(key+'10'+('content'if content else ''))].sum()))
def assess(i):
    out={'n':len(i),'clusters':len(set(slot[i]))}
    if not len(i):return out
    sub=i[pos[i]==0]
    out['double']=int((hit[sub,0]&hit[sub^1,0]).sum());out['denom']=len(sub)
    out['eligible']=bool(out['double']>len(sub)/2)
    out['arms']={k:dict(ok=int(hit[i,h].sum()),both=int((hit[sub,h]&hit[sub^1,h]).sum()),margin=ci(m[:,h],i),error=ci(err[:,h],i),
            lost=int((hit[i,0]&~hit[i,h]).sum()),gained=int((~hit[i,0]&hit[i,h]).sum())) for h,k in enumerate(arms)}
    out['paths']={};out['rescue']={}
    for b in ['mid','full']:
        for k in ['H','M','HM']:
            h=j(b+'off'+k);p=j(b+'peer'+k);n=int((hit[i,0].sum()-hit[i,h].sum()))
            x=ci(m[:,0]-m[:,h],i);y=ci(m[:,p]-m[:,h],i)
            out['paths'][b+k]=dict(loss=x,excess=y,net=n,passLocal=bool(x[1]>0 and y[1]>0 and n>0))
    if np.all(mapping[i]<2):
        out['cross']={key:difference(i,key)for key in ['mid','full','midH','midM','early']}
        out['content']={key:difference(i,key,True)for key in ['mid','full']}
    for b in ['mid','full','early']:
        r=j(b+'00');d=b+'damage'if b=='early'else b+'rev';h=j(d)
        tests=[d,b+'11']+(['earlypeer']if b=='early'else [])
        c={key:ci(err[:,j(key)]-err[:,r],i)for key in tests}
        saved=int((~still[i,h]&still[i,r]).sum());lost=int((still[i,h]&~still[i,r]).sum())
        net=int(hit[i,r].sum()-hit[i,h].sum())
        out['rescue'][b]=dict(over=c,saved=saved,lost=lost,net=net,passLocal=bool(all(v[1]>0 for v in c.values())and net>0 and saved>lost))
    return out
def stats():
    assert (M/'done.json').exists()
    load_data()
    results={}
    for h,k in enumerate(names2):
        i=a[mode==h]
        results[k]={s:assess(i[mask[i]]) for s,mask in [('X',mapping==0),('Y',mapping==1),('direct',mapping==2),('codes',mapping<2),('common',(mapping<2)&common)]}
    ok=all(result[q]['eligible']for result in results.values() for q in ['X','Y'])
    write(R/'conclusion.json',dict(run=run,center='skipped',bothCodeEligibility=ok,results=results,common=a[common&(mapping<2)].tolist(),pilot=read(R/'choice.json')))
    cases()

def cases():
    top=join('ids');lv=join('logits')
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    def decode(i):return tk.decode([int(i)],skip_special_tokens=False)
    with (R/'case_results.jsonl').open('w',encoding='utf8')as out:
        for i,r in enumerate(rows):
            acts={}
            for p,key in enumerate(arms):
                acts[key]=dict(source=int(donor[i,p]),winner=decode(ids[i,p]),ok=bool(hit[i,p]),top3=top[i,p].tolist(),
                 logits=lv[i,p].tolist(),goal=float(opts[i,p,idx[i]]),other=float(opts[i,p,idx[i]^1]),gap=float(m[i,p]))
            out.write(json.dumps(dict(**r,phase='held',tokens=doc['seq'][i],acts=acts),ensure_ascii=False)+'\n')
        c=R/'pilot';d=read(c/'llama.json');rr=read(c/'rows.json')
        for start in (0,384):
            b=np.load(c/f'main/{start}.npz')
            for h,r in enumerate(rr[start:start+384]):
                i=start+h;q=words.index(r['answer'])
                out.write(json.dumps(dict(**r,phase='pilot',tokens=d['seq'][i],top3=b['ids'][h].tolist(),logits=b['logits'][h].tolist(),
                    winner=decode(b['ids'][h,0]),ok=bool(b['ids'][h,0]==tokens[q]),gap=float(b['option'][h,q]-b['option'][h,q^1])),ensure_ascii=False)+'\n')
if __name__=='__main__':stats()
