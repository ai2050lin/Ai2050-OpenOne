"""Separate rule switch at fixed key from key switch at fixed rule."""
from p4772_lookup import *
from functools import lru_cache
import csv
doc=read(R/'llama.json');tok=np.array(doc['cols'])[:,0]
@lru_cache(None)
def resample(n):return np.random.default_rng(4772).multinomial(n,[1/n]*n,4000)/n
def ci(x,index):
    if not len(index):return None
    _,b=np.unique(slot[index],return_inverse=True)
    mu=np.bincount(b,weights=np.asarray(x)[index])/np.bincount(b)
    return [float(mu.mean()),*np.percentile(resample(len(mu))@mu,[2.5,97.5]).tolist()]
def setup(stage='main'):
    global a,idx,rows,rr,frame,dom,slot,order,query,side,arms,j,lock,ok,win,g,u,z,y,m,d,left,right,run,start,folder,seq,reg,stem
    folder=R/stage;assert (folder/'done.json').exists()
    if stage=='main':
        start=640;rows=read(R/'rows.json');seq=doc['seq'];reg=doc['reg'];stem=''
    else:
        aux=read(R/(stage+'_input.json'));start=0;rows=aux['rows'];seq=aux['seq'];reg=aux['reg'];stem=stage+'_'
    run='P4772/'+stage+'/'+sha(R/(stem+'seal.json'))[:16]
    rr=rows[start:];idx=np.arange(len(rr))
    frame,dom,slot,order,query,side=[np.array([r[k]for r in rr])for k in ['frame','domain','slot','order','query','side']]
    left,right,ans=[np.array([voc.index(r[k])for r in rr])for k in ['left','right','answer']]
    lock=read(M/'lock.json');arms=lock['arms']if stage=='main'else read(folder/'arms.json');j=arms.index
    files=[np.load(folder/f'part{x}.npz')for x in range(start,len(rows),640)]
    assert all(len(p['changed'])==0 for p in files)
    a={k:np.concatenate([p[k]for p in files],axis=int(k.startswith('branch')))for k in files[0].files if k not in ['err','maxerr','changed','units','direct']}
    g=a['branchGate'].transpose(1,0,2);u=a['branchUp'].transpose(1,0,2);z=a['branchZ'].transpose(1,0,2)
    y=a['option'];win=a['ids'][:,:,0];ok=win==tok[ans,None]
    m=y[idx,:,left]-y[idx,:,right];d=m[:,:1]-m
def cell(i):
    q=j('pairExtra');b=j('backPair')
    pos=d[:,j('pos')];neg=d[:,j('u11873')]
    cancellation=abs(pos)+abs(neg)-abs(d[:,j('pair')])
    return dict(n=len(i),margin=ci(m[:,0],i),correct={k:int(ok[i,h].sum())for h,k in enumerate(arms)},
      flips={k:int((win[i,h]!=win[i,0]).sum())for h,k in enumerate(arms)},drop={k:ci(d[:,h],i)for h,k in enumerate(arms)},
      saved=int((ok[i,0]&~ok[i,q]&ok[i,b]).sum()),lost=int((ok[i,0]&ok[i,q]&~ok[i,b]).sum()),
      posVsCtl=ci(pos-d[:,j('posCtl')],i),cancel=ci(cancellation,i),
      restored=ci(abs(d[:,q])-abs(d[:,b]),i),
      signedOpposition=int(((pos[i]>0)&(neg[i]<0)).sum()),
      activation={str(uid):[ci(v[:,0,h],i)for v in [g,u,z]]for h,uid in enumerate(G8)})
def path(i,k):
    q=j(k);r=j(k+'_pair');c=j(k+'_ctl');err=abs(d)
    move=lambda t:np.linalg.norm(z[:,t,[0,*range(2,10)]]-z[:,0,[0,*range(2,10)]],axis=1)
    peer=ci(move(q)-move(j('peer'+k[1:])),i)if k in ['h23','h30']else None
    rec=dict(vsPeer=peer,meanMove=ci(move(q),i),improve={v:ci(err[:,q]-err[:,j(k+'_'+v)],i)for v in ['pair','pos','neg','ctl']},
        vsControl=ci(err[:,c]-err[:,r],i),net=int((win[i,q]!=win[i,0]).sum()-(win[i,r]!=win[i,0]).sum()),
        correctNet=int(ok[i,r].sum()-ok[i,q].sum()),rescue=int((ok[i,0]&~ok[i,q]&ok[i,r]).sum()),
        harm=int((ok[i,0]&ok[i,q]&~ok[i,r]).sum()))
    rec['passed']=bool((peer is None or peer[1]>0)and rec['improve']['pair'][1]>0 and rec['vsControl'][1]>0 and rec['net']>0)
    return rec
def contrast(i,delta,h):
    assert (slot[i]==slot[i^delta]).all()
    return {k:ci(x-x[idx^delta],i) for k,x in dict(margin=m[:,0],gate=g[:,0,h],up=u[:,0,h],z=z[:,0,h],positive=d[:,j('pos')],neg=d[:,j('u11873')]).items()}
def analyze():
    out={}
    for f in dict.fromkeys(frame):
        out[f]={}
        for t in dict.fromkeys(dom[frame==f]):
            i=idx[(frame==f)&(dom==t)];h=int(t=='transport')
            pair=i[side[i]==0]
            q=out[f][t]=dict(sides=[cell(i[side[i]==a0])for a0 in [0,1]],paths={k:path(i,k)for k in ['h23','h30','joint','all23','all30','allJoint']})
            if f=='category':
                q['eligible']=all(ok[i[side[i]==b],0].mean()>.5 for b in [0,1]);continue
            both=ok[:,0]&ok[idx^1,0];p=pair[both[pair]]
            q.update(both=len(p),n=len(pair),eligible=bool(len(p)>len(pair)/2),task=contrast(pair,1,h),
               fixedMapping=contrast(i[query[i]==0],2,h),keyOnly=contrast(i[query[i]==0],3,h),
               byQuery=[int(both[pair[query[pair]==b]].sum())for b in [0,1]],byOrder=[int(both[pair[order[pair]==b]].sum())for b in [0,1]],
               congruent=int(ok[i[query[i]==side[i]],0].sum()),inverted=int(ok[i[query[i]!=side[i]],0].sum()),
               bothContrast=contrast(p,1,h),qualifiedSides=[cell(p^x)for x in [0,1]]if len(p)else [],
               pairedHits={name:int((ok[pair,k]&ok[pair^1,k]).sum())for k,name in enumerate(arms)})
            print(f,t,q['both'],q['n'],q['byOrder'],q['congruent'],q['inverted'],'task',np.round([x[0]for x in q['task'].values()],3),'key',np.round([x[0]for x in q['keyOnly'].values()],3))
    if 'category'in out:
        comp=out['category'];extra=out['vehicle']={}
        I=idx[(dom=='vehicle_animal')&(side==0)]
        for t in comp:
            i=idx[(dom==t)&(side==0)]
            assert np.array_equal(slot[I],slot[i]) and np.array_equal(order[I],order[i])
            v=d[:,j('u1978')];x=np.zeros(len(idx));x[I]=abs(v[i])-abs(v[I])
            extra[t]=ci(x,I)
            print(t,[(q['correct']['clean'],q['correct']['u1978'],round(q['drop']['u1978'][0],3))for q in comp[t]['sides']],extra[t])
    return out
def cases():
    with (R/(stem+'case_results.jsonl')).open('w',encoding='utf8')as fp:
        for row,r in enumerate(rows):
            k=row%640
            if not k:p=np.load(folder/f'part{row-k}.npz')
            top=p['natural_ids'][k].tolist()
            v=dict(run=run,row=row,**r,ids=seq[row],reg=reg[row],file=f'{folder.name}/part{row-k}.npz',index=k,top=top,greedyCorrect=top[0]==int(tok[voc.index(r['answer'])]))
            if row>=start:
                i=row-start;v.update(winners=win[i].tolist(),correct=ok[i].tolist(),margin=m[i].tolist())
            fp.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    setup(*sys.argv[1:]);out=analyze();cases()
    write(R/(stem+'conclusion.json'),dict(run=run,model=doc['model'],arms=arms,results=out))
