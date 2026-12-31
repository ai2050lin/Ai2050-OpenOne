"""Post-hoc, family averages on crossed sources. Bootstrap only recipients, conditional on frozen donors."""
from p4800_stats import *
def main():
    d=read(R/'test.json');s=read(R/'stats.json');g=collections.defaultdict(dict);h=collections.defaultdict(dict)
    for y in map(json.loads,(R/'case_results.jsonl').read_text('utf8').splitlines()):
        if y['stage']=='base':continue
        (g if y['stage']=='route'else h)[y['case']][y['arm']]=y
    profiles=[]
    for c,t in enumerate(d['receivers']):
        x=g[c]
        def diff(a,b):return x[a]['ab']-x[b]['ab']
        def meanZ(k):return avg([abs(h[c][k+a if k else a*2]['setZ']-x['natural']['z']) for a in 'AB'])
        v=diff('AA','BB');ctrl=diff('ctrlA','ctrlB');h6=diff('h6A','h6B');h22=diff('h22A','h22B')
        profiles.append(dict(case=c,family=t['family'],name=t['name'],slot=t['slot'],joint=v,control=ctrl,excess=v-ctrl,h6=h6,h22=h22,headDiff=h6-h22,conflict=diff('AB','BA'),full=meanZ('full'),team=meanZ('team'),baseline=meanZ(''),active=meanZ('active'),gain=meanZ('active')-meanZ('team'),hurtA=not x['AA']['held'],hurtB=not x['BB']['held'],weak=t['prediction']=='loss',crossA=x['AA']['answer'].strip(),crossB=x['BB']['answer'].strip()))
    table('per_case',profiles)
    rng=np.random.default_rng(4800);res=[]
    for panel in ['exact','strict','otherFruit','control','legacy']:
        cs=s['groups'][panel];fam=sorted(set(profiles[c]['family']for c in cs))
        sch=rng.integers(0,len(fam),size=(10000,len(fam)))
        for k in ['joint','control','excess','headDiff','conflict','gain']:
            xs=np.array([avg([profiles[c][k]for c in cs if profiles[c]['family']==m])for m in fam])
            lo,hi=np.percentile(xs[sch].mean(1),[2.5,97.5])
            res.append(dict(panel=panel,measure=k,n=len(xs),mean=avg(xs),positive=int((xs>0).sum()),lo=float(lo),hi=float(hi)))
    table('family',res)
    for x in res:
        if x['panel']=='exact':print(x)
    ix=s['groups']['exact']
    print('wrong',[(c,x['name'],x['slot'],x['crossA'],x['crossB'])for c,x in enumerate(profiles)if c in ix and (x['hurtA']or x['hurtB'])])
    print('predicted',[(p,sum(profiles[c]['hurtA']or profiles[c]['hurtB']for c in s['groups'][p]),len(s['groups'][p]))for p in ['low','high']])
    print('same gate',sum(h[c]['team'+k]['held']!=h[c]['block'+k]['held']for c in ix for k in 'AB'))
    print('actual',sum(x['status']!='single' for c in ix for x in [g[c]['AA'],g[c]['BB']]))
if __name__=='__main__':main()
