"""Exploratory within-action comparisons. One ordered partner average per receiver."""
from p4793_stats import *
def make():
    verify(R/'lock.json');atlas.mkdir(exist_ok=True,parents=True)
    spec=read(R/'test.json');doc=read(R/'panel.json');b=read(R/'base/outputs.json');G=spec['groups'];ix=spec['receivers']
    units=[];rows=[];fields=[];sem=[];pairs=[]
    h=np.load(R/'base/trace.npz');z=dict(np.load(R/'base/nodes.npz'));ranking=np.load(R/'ranking.npz')
    for x in b:
        i=x['seq'];d=spec['cases'].get(str(i));a=x['at']
        rows.append({k:v for k,v in x.items()if k not in ['tokens','applied','logit','rival','lp']}|dict(positionA=len(doc['seq'][i])-1,positionD=len(doc['seq'][i])+a-1 if a>0 else None,
            s=d['s']if d else None,o=d['o']if d else None,matched=d['match']if d else None))
    union={t:sorted({n for g in G.values()if g['site']==t for n in g['units']})for t in 'AD'}
    for key,g in G.items():
        site=g['site'];kind='action'if site=='A'else 'detail';scores=ranking[key]
        pos=[i for i in ix if b[i][kind]==key]
        neg=[i for i in ix if b[i][kind]!=key and (site=='A'or b[i]['action']==verbs[key])]
        for m in ('units','ctrl'):
            for j,n in enumerate(g[m]):
                q=z[site+'z'][:,n];ds=float(q[pos].mean()-q[neg].mean())if pos and neg else None
                units.append(dict(key=key,site=site,role=m,rank=j+1,unit=n,allGroups=' '.join(k for k,v in G.items()if n in v['units']),
                    fitDz=scores[0,n],downRead=scores[1,n],fitRms=scores[2,n],fitScore=scores[3,n],testN=len(pos),testDz=ds,testScore=ds*scores[1,n]if ds!=None else None))
                if m=='units':
                    for i in pos:
                        fields.append(dict(seq=i,name=b[i]['name'],site=site,key=key,unit=n,gate=z[site+'gate'][i,n],up=z[site+'up'][i,n],z=q[i],read=q[i]*scores[1,n]))
    S={k+str(j):h['h'+str(j)][f,ix]for k,f in [('name',0),('end',1)]for j in (0,8,14,36)}
    for t in 'AD':
        for region in 'AD':S[t+'_at_'+region]=z[region+'z'][ix][:,union[t]]
    noun=[set(doc['seq'][i][k]for k in doc['spans'][i])for i in ix]
    for echo in [True,False]:
        for mode in ('within','across'):
            a=np.zeros((len(ix),len(ix)),bool);o=a.copy()
            for l,i in enumerate(ix):
                for r,j in enumerate(ix):
                    u,v=b[i],b[j]
                    if noun[l]&noun[r] or u['name']==v['name']or u['action']!=v['action']:continue
                    if not echo and (u['echo']or v['echo']):continue
                    if mode=='within'and (u['tokens'][0]!=v['tokens'][0]or u['form']!=v['form']):continue
                    if mode=='across'and u['form']==v['form']:continue
                    (a if u['detail']==v['detail']else o)[l,r]=True
            keep=a.any(1)&o.any(1)
            for name,X in S.items():
                y=X.astype(float)
                for f in range(2):
                    m=np.array([i%2==f for i in ix]);y[m]-=y[m].mean(0)
                y/=np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-9);C=y@y.T
                mean=lambda A:float(((C*A).sum(1)[keep]/A.sum(1)[keep]).mean())
                sem.append(dict(includeEcho=echo,mode=mode,stage=name,n=int(keep.sum()),same=mean(a),other=mean(o),delta=mean(a)-mean(o)))
    for k,g in G.items():
        if g['site']=='A':continue
        q=sorted(set(g['units'])&set(G[verbs[k]]['units']))
        pairs.append(dict(action=verbs[k],detail=k,count=len(q),shared=' '.join(map(str,q))))
    for fn,data in [('natural',rows),('units',units),('nodes',fields),('geometry',sem),('pairs',pairs)]:save(atlas/(fn+'.csv'),data)
    print('unique',list(map(len,union.values())),'cross',sorted(set(union['A'])&set(union['D'])),collections.Counter(x['count']for x in pairs))
    for t in 'AD':
        for m in ['units','ctrl']:
            v=[x['testScore']for x in units if x['site']==t and x['role']==m and x['testScore']!=None];print(t,m,sum(x>0 for x in v),len(v))
    for q in sem:
        if not q['includeEcho']:print(q['mode'],q['stage'],q['n'],round(q['delta'],4))
if __name__=='__main__':make()
