"""Donor/receiver crossing with the original and relaxed strata separately reported."""
from p4790_stats import *
q=read(H/'assign.json');rec=q['receivers']
def summarize():
    G=grid(R);X=grid(H)
    shared=[k for k in X if k in G];maxerr=max(abs(G[k]['gap']-X[k]['gap'])for k in shared)
    assert maxerr<.01 and all(G[k]['top']==X[k]['top']for k in shared)
    out={'replay':len(shared),'replayError':maxerr,'contrasts':{},'rescue':[]}
    links=[];summ=[];rr=[]
    for m in ['ab','bc','extras']:
        for j,k in q[m]:links.append(dict(pair=m,**paired(j,k,G)))
    save(H/'pairs.csv',links)
    A=[j for j,k in q['ab']];B=[j for j,k in q['bc']];C=[k for j,k in q['bc']];extra=sum(q['extras'],[])
    buckets=dict(A=A,B=B,C=C,extra=extra)
    out['categories']=buckets
    out['sameLead']={k:sum(G[i,0,'raw',None]['top']==G[i,1,'raw',None]['top'] for i in ids) for k,ids in buckets.items()}
    def gain(i,f,k,d):return X[i,f,k,d]['gap']-X[i,f,'off',None]['gap']
    for f in (0,1):
        for op in ['joint','gate','up']:
            for m,pairs in [('ab',q['ab']),('bc',q['bc']),('strict',[[k['i'],k['j']]for k in links if k['pair']=='bc' and k['strict']]),('extra',q['extras'])]:
                if not pairs:continue
                a=np.array([[gain(i,f,op,j)-gain(i,f,op,k)for j,k in pairs]for i in rec if i>=2])
                out['contrasts'][f'{m}{f}{op}']=bootstrap(a)
            for k,ids in buckets.items():
                if not ids:continue
                for i in rec:
                    v=[X[i,f,op,d]for d in ids]
                    r=dict(row=i,name=rows[i]['name'],form=f,arm=op,group=k,n=len(ids),gain=float(np.mean([gain(i,f,op,d)for d in ids])),lost=lost(X,i,f),flower=sum(exact(y,'flower')for y in v),original=sum(y['sameText'] and y['stop']!='limit'for y in v),truncated=sum(y['stop']=='limit'for y in v))
                    if r['lost']:out['rescue'].append(r)
                    summ.append(r)
                for j in ids:
                    rr.append(dict(group=k,row=j,donor=rows[j]['name'],form=f,arm=op,n=len(rec)-2,mean=np.mean([gain(i,f,op,j)for i in rec if i>=2]),top=G[j,f,'raw',None]['top'],answer=G[j,f,'raw',None]['answer']))
    save(atlas/'receiver.csv',summ);save(atlas/'donor.csv',rr)
    out['strict']=sum(k['pair']=='bc' and k['strict'] for k in links)
    out['controls']=[X[i,f,'otherForm',i]['answer'] for i in rec for f in (0,1)if lost(X,i,f)]
    write(H/'summary.json',out)
    for k,d in out['contrasts'].items():print(k,round(d['mean'],4),np.round(d['ci'],4),d['posPairs'],d['posR'])
    for x in out['rescue']:
        if x['arm']=='joint':print(x)
if __name__=='__main__':summarize()
