"""P4780. Sentence-level estimands, no selection of new heads or thresholds."""
from p4780_audit import *
from functools import lru_cache
@lru_cache(None)
def boot(n):return np.random.default_rng(4780).multinomial(n,np.full(n,1/n),5000)/n
def ci(y,i,family=1):
    bins,q=np.unique(slot[i],return_inverse=True)
    if not len(i):return [None]*3
    v=np.bincount(q,weights=y[i])/np.bincount(q)
    return [float(v.mean()),*np.percentile(boot(len(v))@v,[2.5/family,100-2.5/family]).tolist()]
def table(file,ar):
    with (release/file).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(ar[0]));w.writeheader();w.writerows(ar)
def join(k,axis=0):return np.concatenate([p[k]for p in files],axis=axis)
def load():
    global files,valid,opt,ids,logits,m,E,hit,U,G,z,Z,bad,mass,proj,acted,lookup,qual
    files=[np.load(part(i))for i in range(0,N,256)]
    valid=~np.isin(slot,read(R/'audit.json')['excludedSlots'])
    ids=join('ids');opt=join('option').astype(float);logits=join('logits')
    m=opt[a,:,idx]-opt[a,:,idx^1];E=abs(m-m[:,0,None]);hit=ids[:,:,0]==tokens[idx,None]
    bad=ids[:,:,0]!=ids[:,0,0,None]
    U,G,z,Z=[join(k,1).T.astype(float)for k in ['up','gate','before','applied']]
    mass,proj,acted=[{h:join(k+h,1).swapaxes(0,1).astype(float) for h in heads}for k in ['mass','project','applied']]
    lookup=a%32//2;qual=[]
    for l in range(16):
        i=a[valid&(lookup==l)&(a%2==0)]
        both=hit[:,0]&hit[a^1,0]
        q={k:rows[2*l][k]for k in ['style','H','D','F']}
        for h,sub in [('both',valid),('letter',mode==0),('role',mode==1)]:
            r=i[sub[i]];w=int(both[r].sum())
            q[h]=dict(n=len(r),wins=w,passGate=w>len(r)/2)
        qual.append(q)
def summary(st,i):
    b=j('all');q=j('fixGU');names=sources[st]
    group={}
    for t,k in enumerate(arms):
        group[k]=dict(ok=int(hit[i,t].sum()),m=ci(m[:,t],i),error=ci(E[:,t],i),absUp=ci(abs(U[:,t]-U[:,0]),i),
            flips=int(((U[i,t]>0)!=(U[i,0]>0)).sum()),signed=ci(m[:,t]-m[:,0],i))
    over={k:ci(E[:,j(k)]-E[:,q],i)for k in ['all','fixpeer','fixopposite','fixG','fixU']}
    net=group['fixGU']['ok']-group['all']['ok']
    ret=int((bad[i,b]&~bad[i,q]).sum());lost=int((~bad[i,b]&bad[i,q]).sum())
    ok=bool(group['all']['signed'][2]<0 and group['all']['ok']<group['clean']['ok'] and net>0 and ret>lost and min(over[k][1]for k in ['all','fixpeer','fixopposite'])>0)
    eff={};ds={h:2*(2*rank[h]-1) for h in names}
    for h in names:
        f=ds[h];u=j(h);c=j(h+'Equal');mult=3 if st=='full'else 1
        r={k:ci(f*U[:,p],i,mult)for p,k in enumerate(arms)}
        diff=ci(f*(U[:,0]-U[:,u]),i,mult);ctl=ci(f*(U[:,c]-U[:,u]),i,mult)
        loss=ci(m[:,c]-m[:,u],i,mult)
        eff[h]=dict(up=r,margin=ci(f*m[:,0],i,mult),loss=diff,over=ctl,lossM=loss,
             reduced=bool(diff[1]>0 and ctl[1]>0),behavior=bool(loss[1]>0 and group[h]['ok']<min(group[h+'Equal']['ok'],group['clean']['ok']) and group[h]['signed'][2]<0),
             vs={y:ci((f-ds[y])*U[:,0],i,mult)for y in names if y!=h},
             single={x:ci(f*(U[:,0]-U[:,j(h+x)]),i,mult) for x in heads},
             upMatch=int(((U[i,0]>0)==rank[h][i]).sum()),
             contexts={k+str(val):ci(f*U[:,0],i[rowsflag(i,k,val)])for k in names if k!=h for val in [0,1]})
    return dict(n=len(i),pairs=len(np.unique(slot[i])),arms=group,sources=eff,rescue=dict(over=over,net=net,returned=ret,newLost=lost,passTest=ok))
def rowsflag(i,k,val):return np.array([rows[q][k]==val for q in i],dtype=bool)
def save_cases():
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for i,r in enumerate(rows):
            item=dict(r,run=run,valid=bool(valid[i]),position=len(doc['seq'][i])-1,input_ids=doc['seq'][i],regions=doc['reg'][i],
              arms=arms,words=words,top3=ids[i].tolist(),logits=logits[i].tolist(),options=opt[i].tolist(),m=m[i].tolist(),
              correct=hit[i].tolist(),gate=G[i].tolist(),up=U[i].tolist(),before=z[i].tolist(),applied=Z[i].tolist(),
              mass={h:v[i,0].tolist()for h,v in mass.items()},project={h:v[i,0].tolist()for h,v in proj.items()})
            f.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
def main():
    load();check_write(R,2<<30);release.mkdir(exist_ok=True)
    groups={}
    for st in sources:
        groups[st]={}
        for k,sub in [('both',valid),('letter',mode==0),('role',mode==1),('LR',idx<2),('XY',idx>=2)]:
            i=a[valid&(style==st)&sub]
            r=summary(st,i)
            r['eligibility']=all(q[k]['passGate'] for q in qual if q['style']==st) if k in ['letter','role','both'] else None
            groups[st][k]=r
    write(R/'conclusion.json',dict(run=run,qual=qual,groups=groups,usable=int(valid.sum())))
    save_cases();print(run,len(arms),[(q['both']['wins'],q['letter']['wins'],q['role']['wins'])for q in qual])
if __name__=='__main__':main()
