"""P4779. Paired contrasts on complete sentence blocks, no selection of new units."""
from p4779_audit import *
from functools import lru_cache
@lru_cache(None)
def boot(k):
    return np.random.default_rng(4779).multinomial(k,np.full(k,1/k),5000)/k
def ci(x,i,adjust=False):
    q,r=np.unique(slot[i],return_inverse=True)
    if len(q)==0:return [None]*3
    y=np.bincount(r,weights=x[i])/np.bincount(r)
    tail=2.5/(3 if adjust else 1)
    return [float(y.mean()),*np.percentile(boot(len(q))@y,[tail,100-tail]).tolist()]
def table(name,arr):
    with (release/name).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(arr[0]));w.writeheader();w.writerows(arr)
def join(k,axis=0):return np.concatenate([p[k]for p in files],axis=axis)
def load():
    global files,U,G,Z,E,Y,hit,m,opt,ids,logits,ap,rms,num,valid,du,gain,correct,changed,seg,split,delta
    files=[np.load(part(i))for i in range(0,n,256)]
    U,G,Z,ap,rms,num=[join(k,1).T.astype(float)for k in ['up','gate','before','applied','rms','numer']]
    opt=join('option').astype(float);ids=join('ids');logits=join('logits')
    m=opt[a,:,idx]-opt[a,:,idx^1];E=abs(m-m[:,:1])
    hit=ids[:,:,0]==tokens[idx,None];changed=ids[:,:,0]!=ids[:,0,0,None]
    valid=~np.isin(slot,read(R/'audit.json')['excludedSlots'])
    du=U-U[:,:1];gain=E[:,j('off3')]-E[:,j('fixGU')]
    correct=hit[:,j('fixGU')].astype(int)-hit[:,j('off3')].astype(int)
    seg={}
    for w in ['mid','b19','b20','tail','joint']:
        A,B,C,D=[m[:,j(w+v)]for v in ['00','01','10','11']]
        seg[w]=dict(T=(A+B-C-D)/2,C=(A+C-B-D)/2,D=B-C,I=(A-B-C+D)/2)
    for k,u,v in [('plus','joint','mid'),('inter','joint','mid'),('lateInter','tail','b19')]:
        seg[k]={p:seg[u][p]-seg[v][p]-(seg['tail'][p] if k=='inter' else seg['b20'][p] if k=='lateInter' else 0)for p in seg[u]}
    # Exact numerator decomposition. Only the changed projected writes at 15/H8 and 17/H24,27 are isolated.
    proj={k:join('proj'+k) for k in ['8','24','27']}
    trace=[np.load(R/'aligned'/f'trace{i}.npz')for i in range(0,n,256)]
    for p,q in zip(files,trace):
        assert float(q['maxError'])<1e-4
        for k in ['gate','up']:dif(q[k],p[k],1e-4)
        for k in ['enter24','enter27']:
            dif(q[k][0],p[k][0],1e-4)
            assert np.linalg.norm(q[k][1]-q[k][0])>1e-3
    induced={k:np.concatenate([(q['enter'+k][1]-q['enter'+k][0])@p['coef'+k] for p,q in zip(files,trace)])for k in ['24','27']}
    split={}
    for mask in range(1,8):
        h=j('off'+str(mask));tot=num[:,h]-num[:,0]
        raw=dict(H8=-proj['8']*bool(mask&1),H24=-proj['24'] if mask&2 else induced['24']*bool(mask&1),H27=-proj['27'] if mask&4 else induced['27']*bool(mask&1))
        raw['other']=tot-sum(raw.values());y={k:v/rms[:,0]for k,v in raw.items()}
        y['norm']=num[:,h]*(1/rms[:,h]-1/rms[:,0]);dif(sum(y.values()),du[:,h])
        split['off'+str(mask)]=y
def summary(i):
    b=j('off3');q=j('fixGU')
    best={k:ci(E[:,j(k)]-E[:,q],i)for k in ['off3','fixequal','fixwrong','fixanti','fixorder','fixtopic','fixG','fixU']}
    net=int(correct[i].sum());saved=int((changed[i,b]&~changed[i,q]).sum());lost=int((~changed[i,b]&changed[i,q]).sum())
    armsum={}
    for h,k in enumerate(arms):
        armsum[k]=dict(ok=int(hit[i,h].sum()),margin=ci(m[:,h],i),err=ci(E[:,h],i),flip=int(((U[i,0]>0)!=(U[i,h]>0)).sum()),
             up=ci(du[:,h],i),absUp=ci(abs(du[:,h]),i),absGate=ci(abs(G[:,h]-G[:,0]),i))
    extra={}
    for v,w in [('off1','ctl15'),('off2','ctl17'),('off3','control'),('back24','back27'),('backpair','off1'),('back24','off1'),('back27','off1')]:
        h=j(v);r=j(w)
        extra[v+'-'+w]=dict(absU=ci(abs(du[:,h])-abs(du[:,r]),i),err=ci(E[:,h]-E[:,r],i),margin=ci(m[:,h]-m[:,r],i))
    dec={}
    for k,y in split.items():
        v=du[i,j(k)]
        dec[k]={p:[float(x[i].mean()),float(abs(x[i]).mean()),float(x[i]@v/(v@v))]for p,x in y.items()}
    return dict(n=len(i),slots=len(set(slot[i])),arms=armsum,over=best,saved=saved,lost=lost,net=net,
        passLocal=bool(min(best[k][1]for k in ['off3','fixequal','fixwrong'])>0 and net>0 and saved>lost),extra=extra,upDecomp=dec,
        windows={w:{p:ci(y,i)for p,y in z.items()}for w,z in seg.items()})
def counts(i):
    return dict(n=len(i),orig=int(hit[i,0].sum()),damaged=int(hit[i,j('off3')].sum()),rescued=int(hit[i,j('fixGU')].sum()),net=int(correct[i].sum()),
        flips=int(((U[i,0]>0)!=(U[i,j('off3')]>0)).sum()),gain=float(gain[i].mean()),up=float(U[i,0].mean()),damagedUp=float(U[i,j('off3')].mean()))
effects={'second':rank,'RY':idx%2,'weather':topic}
def condition(i,flag):
    # Match within key x cue x baseline and damaged margin bins. No pairwise causal interpretation.
    strata=lex*18+mode*9+3*np.digitize(m[:,0],[0,1])+np.digitize(m[:,j('off3')],[0,1])
    weight=0.;dg=0.;dn=0.
    for s in np.unique(strata[i]):
        x,y=[i[(strata[i]==s)&(flag[i]==u)] for u in [0,1]]
        w=min(len(x),len(y))
        if not w:continue
        weight+=w;dg+=w*(gain[y].mean()-gain[x].mean());dn+=w*(correct[y].mean()-correct[x].mean())
    if not weight:return None
    return [int(weight),float(dg/weight),float(dn/weight)]
def contrasts(i):
    out={}
    for k,f in effects.items():
        assert np.all(np.bincount(slot[i],weights=2*f[i]-1)==0)
        fn=lambda y:ci(2*(2*f-1)*y,i,True)
        out[k]=dict(gain=fn(gain),up=fn(U[:,0]),displacement=fn(du[:,j('off3')]),net=fn(correct),matched=condition(i,f),
            cells=[counts(i[f[i]==b])for b in (0,1)])
    return out
def save_cases():
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for i,r in enumerate(rows):
            rec=dict(r,run=run,valid=bool(valid[i]),input_ids=doc['seq'][i],position=len(doc['seq'][i])-1,
                words=words,arms=arms,logits=logits[i].tolist(),top3=ids[i].tolist(),options=opt[i].tolist(),
                correct=hit[i].tolist(),m=m[i].tolist(),gate=G[i].tolist(),up=U[i].tolist(),applied=ap[i].tolist(),
                rawZ=Z[i].tolist(),rms=rms[i].tolist(),numerator=num[i].tolist(),upChange={k:{h:float(v[i])for h,v in y.items()}for k,y in split.items()})
            f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n')
def main():
    check_write(R,2<<30);release.mkdir(exist_ok=True);load()
    ok=valid.copy();qual=[]
    for b in range(16):
        i=a[valid&((a%32)//2==b)&(a%2==0)];win=int((hit[i,0]&hit[i+1,0]).sum())
        passes=bool(win*2>len(i));r=rows[b*2]
        qual.append(dict(key=r['key'],order=r['order'],mapping=r['mapping'],mode=r['mode'],wins=win,n=len(i),eligible=passes))
        if not passes:ok[(a%32)//2==b]=False
    out=dict(run=run,qualification=qual,allEligible=bool(np.all(valid==ok)),retained=int(valid.sum()),groups={},effects={},eligibleOnly={})
    for h,mask in [('all',valid),('letter',valid&(mode==0)),('role',valid&(mode==1))]:
        i=a[mask];out['groups'][h]=summary(i);out['effects'][h]=contrasts(i)
        out['eligibleOnly'][h]=summary(a[ok&mask])if (ok&mask).any() else None
    for k,mask in [('LR',lex==0),('XY',lex==1),('demoA',demo==0),('demoB',demo==1)]:
        for h,cond in [('letter',mode==0),('role',mode==1)]:
            i=a[valid&mask&cond];out['effects'][k+h]=contrasts(i)
            out['groups'][k+h]=summary(i)
    cells=[]
    for b in range(32):
        i=a[valid&(idx==b//8)&(rank==b//4%2)&(topic==b//2%2)&(mode==b%2)]
        cells.append(dict(token=words[b//8],rank=b//4%2,topic=b//2%2,mode=b%2,**counts(i)))
    table('tokens.csv',cells)
    write(R/'conclusion.json',out);save_cases()
    print(run,out['retained'],[g['wins']for g in qual],len(arms))
if __name__=='__main__':main()
