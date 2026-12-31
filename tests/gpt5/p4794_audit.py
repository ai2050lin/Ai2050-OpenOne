"""Cross-check reappearance under identical generated prefixes, never pool old or forced trials."""
from p4794_stats import *
def table():
    b=verified('base')
    save(atlas/'natural.csv',[{k:x[k] for k in ('seq','name','role','form','prompt','echo','legacy','text','stop','category','detail','term','at','fine','qualifier')}for x in b])
    candidates=read(R/'groups.json');rank=np.load(R/'rank.npz')
    nodes=[];traces=[];stats={}
    for layer,d in candidates.items():
        for key,cell in d.items():
            if key.startswith('old_'):continue
            for kind in ('units','ctrl'):
                for j,n in enumerate(cell[kind]):
                    a,b1,c,r=rank[layer+key][:,n]
                    nodes.append(dict(block=layer,quantity=key,kind=kind,rank=j+1,unit=n,dz=a,projection=b1,score=c,rms=r))
    save(atlas/'units.csv',nodes)
    a=np.load(R/'first/trace.npz')
    spec=read(R/'first.json')['rows'];tlog=[]
    for l,d in candidates.items():
        data=a['native'+l]
        for i,h in enumerate(spec):
            for n in d[h['detail']]['units']:
                gate,up,z=data[:,i,n]
                tlog.append(dict(row=i,id=h['id'],name=h['name'],role=h['detail'],block=l,unit=n,position=h['earlier'],gate=gate,up=up,z=z))
    save(atlas/'first_nodes.csv',tlog)
    return candidates
def late():
    groups=table()
    b,r,g,valid,d,log=compute('late')
    arr=np.load(R/'late/trace.npz');rows=verified('late')
    loc={(rows[j]['seq'],rows[j]['arm']):m for m,j in enumerate(arr['rows'])}
    z={l:arr['native'+l]for l in groups};nodelog=[];metrics=[];stats={}
    initial={h['id']:i for i,h in enumerate(read(R/'first.json')['rows'])}
    raw=np.load(R/'first/trace.npz')
    start={l:raw['native'+l] for l in groups}
    for i,h in enumerate(r):
        y=g[i];q=h['detail'];tier=h['tier']
        f=dict(row=i,tier=tier,id=h['id'],name=h['name'],quantity=q,valid=i in valid,earlier=h['earlier'],
           now=len(read(R/'late.json')['seq'][i])-1,history=tk.decode(h['history']),early=h['arms']['hitkeep'][0],firstTerm=b[h['id']]['term'] if tier=='free' else '',
           term=y['hitkeep']['term'],clean=y['natural']['answer'],hit=y['hitkeep']['answer'],cleanKO=y['cleanboth']['answer'],hitKO=y['hitboth']['answer'])
        for l,ref in groups.items():
            ids=ref[q]['units'];v=z[l][:,loc[i,'natural']][:,ids];w=z[l][:,loc[i,'hitkeep']][:,ids]
            f['rel'+l]=float(np.linalg.norm(w[2]-v[2])/np.linalg.norm(v[2]))
            f['gain'+l]=float(np.linalg.norm(w[2])/np.linalg.norm(v[2])-1.)
            if tier=='free':
                u=start[l][2,initial[h['id']],ids]
                f['initialToReturn'+l]=float(u@w[2]/np.linalg.norm(u)/np.linalg.norm(w[2]))
            for j,n in enumerate(ids):
                nodelog.append(dict(row=i,id=h['id'],tier=tier,block=l,unit=n,quantity=q,gate=v[0,j],up=v[1,j],z=v[2,j],hitGate=w[0,j],hitUp=w[1,j],hitZ=w[2,j]))
        for arm in ['36','38','both','equal','otherGroup']:
            f['cleanLoss'+arm]=y['natural']['margin']-y['clean'+arm]['margin']
            f['hitLoss'+arm]=y['hitkeep']['margin']-y['hit'+arm]['margin']
            f['excess'+arm]=f['hitLoss'+arm]-f['cleanLoss'+arm]
        for k,val in y.items():
            f[k+'Margin']=val['margin'];f[k+'Hold']=val['hold'];f[k+'Flip']=val['flip']
        metrics.append(f)
    save(atlas/'late_nodes.csv',nodelog);save(atlas/'late_pairs.csv',metrics)
    for tier in ('free','controlled','old'):
        ids=[i for i in valid if r[i]['tier']==tier]
        if not ids: continue
        a=dict(n=len(ids),names=len(set(r[i]['name']for i in ids)),early=collections.Counter(metrics[i]['early']for i in ids))
        if tier=='free':
            a.update(sameWord=sum(metrics[i]['firstTerm']==metrics[i]['term']for i in ids),sameToken=sum(r[i]['target']==token(b[r[i]['id']])for i in ids))
            for l in groups:a['initialToReturn'+l]=float(np.median([metrics[i]['initialToReturn'+l]for i in ids]))
        for k in ['rel36','rel38','gain38','excess38','excessboth','excessequal','cleanLoss38','hitLoss38','hitLossboth','cleanLossboth']:
            s=np.array([metrics[i][k]for i in ids]);a[k]=[float(u)for u in (s.mean(),np.median(s),s.min(),s.max())]
        for k in ['natural','hitkeep','clean36','hit36','clean38','hit38','cleanboth','hitboth','hitequal','cleanequal','hitotherGroup']:
            v=[g[i][k]for i in ids]
            a[k]=dict(flip=sum(y['flip']for y in v),lost=sum(not y['hold']for y in v),changed=sum(not y['exact']for y in v))
        first=list({r[i]['name']:i for i in reversed(ids)}.values())
        a['paired']=paired(*[[not g[i][k]['hold']for i in first]for k in ('hitboth','cleanboth')])
        for k in 'svfo':
            key='hitrestore'+k
            sel=[i for i in ids if key in g[i]and not g[i]['hitboth']['exact']]
            lost=[i for i in sel if not g[i]['hitboth']['hold']]
            a[key]=dict(changed=len(sel),exact=sum(g[i][key]['exact']for i in sel),lost=len(lost),held=sum(g[i][key]['hold']for i in lost))
        stats[tier]=a
        print(tier,a['n'],a['rel36'],a['rel38'],a['gain38'],a['excessboth'],a['hitboth'],a['cleanboth'],a['paired'])
    d['result']=stats;print('late',d['fail'],d['limit'])
    write(R/'lateStats.json',d)
    return log
def longer():
    b,r,G,v,d,t=compute('long');f=verified('first')
    old={(x['seq'],x['arm']):x for x in f}
    bad=[];check=[]
    for x in t:
        i=x['row'];k=x['arm'];u=x['trace'];y=old[r[i]['firstRow'],k]
        if u['tokens'][:len(y['tokens'])]!=y['tokens']:bad.append([i,k])
        check.append(dict(id=x['id'],arm=k,original=tk.decode(r[i]['history']+y['tokens']),result=x['answer'],target=x['detail'],term=x['term'],category=x['category'],stop=u['stop']))
    save(atlas/'extension.csv',check)
    d.update(prefixMismatch=bad,extendedNatural=[h['id']for i,h in enumerate(r)if not G[i]['natural']['exact']],
        originalLostNowPresent=[h['id']for i,h in enumerate(r)if G[i]['both']['hold']])
    print('extension',d)
    write(R/'longStats.json',d)
    return t
if __name__=='__main__':
    assert not (R/'final.json').exists()
    a=first_stats();c=late()
    if (R/'long/done.json').exists():
        e=longer()
        if not (R/'revisit/done.json').exists():sys.exit(0)
        b,r,g,valid,d,jobs=compute('revisit')
        print('revisit',d)
        write(R/'revisitStats.json',d)
        with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
            for stage,items in [('base',[dict(trace=x)for x in verified('base')]),('first',a),('late',c),('long',e),('revisit',jobs)]:
                for x in items:f.write(json.dumps(dict(stage=stage,**x),ensure_ascii=False)+'\n')
