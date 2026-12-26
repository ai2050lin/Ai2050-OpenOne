from p4637_base import *
def main():
    check_write(I,1<<28)
    d=read(I/'design.json');l=read(I/'lock.json');ts=l['ts'];tr=l['tr'];rr=d['rows']
    for k,h in l['files'].items():assert sha(ROOT/k)==h,k
    assert l['time']<read(I/'test1/plan.json')['start']
    for g in ['group','genus','id','name']:
        assert not set(rr[i][g]for i in tr)&set(rr[i][g] for i in ts),g
    fam=defaultdict(lambda:defaultdict(list))
    for j,i in enumerate(ts):fam[rr[i]['group']][rr[i]['id']].append(j)
    def agg(x):
        return np.array([np.mean([x[n].mean()for n in f.values()])for f in fam.values()])
    y,z=np.load(I/'test1/y.npy').astype(float);delta=z-y
    first=np.argmax(y,axis=1);second=np.argsort(y)[:,-2];post=z.argmax(1);fl=first!=post
    a=np.arange(len(ts));b={k:v[ts]for k,v in np.load(I/'base.npz').items()}
    e={k:v[ts]for k,v in np.load(I/'effect.npz').items()};ed=e['PDV_x14']
    out={}
    def m(x):return x[a,first]-x[a,second]
    def p(x):return x[a,first]-x[a,post]
    def rmse(x):return float(np.sqrt(agg(x**2).mean()))
    def ratio(x):return float(1-np.mean(x))
    def full(x):return agg(x.var(axis=1)*2.2)
    sq0=full(y-b['x14']);sq1=full(ed-delta)
    gn=[1-sq0.mean()/full(y-b['mean']).mean(),1-sq1.mean()/full(delta-e['x14']).mean()]
    sm=read(I/'score1/summary.json')
    assert np.allclose(gn,[sm['start']['x14']['vsMean'][0],sm['delta']['PDV_x14']['vs14'][0]])
    out['check']=gn
    out['topGap']={}
    for k,v in b.items():
        q0=np.argmax(v,axis=1);q1=np.argmax(v+ed,axis=1)
        out['topGap'][k]=dict(rms=rmse(m(v-y)),gain=interval(agg(m(y-b['mean'])**2)-agg(m(v-y)**2),agg(m(y-b['mean'])**2)),flipOld=int(sum(fl&(q0==first))),flipNew=int(sum(fl&(q1==post))),both=int(sum(fl&(q0==first)&(q1==post))),leaderCalls=np.bincount(q0,minlength=11).tolist())
    out['gapDelta']={k:rmse(m(u-delta)) for k,u in e.items()}
    out['flipMedian']={k:float(np.median(abs(p(x)[fl])))for k,x in dict(start=y,end=z,change=delta,baseError=y-b['x14'],changeError=delta-ed).items()}
    out['givenActualChange']=int(sum(fl&((b['x14']+delta).argmax(1)==post)))
    out['flipExamples']=[dict(name=rr[ts[j]]['name'],gold=rr[ts[j]]['gold'],index=ts[j],start=int(first[j]),post=int(post[j]),scores=[center(x[j]).tolist()for x in (y,z,b['x14'],b['x14']+ed,y+ed)])for j in np.where(fl)[0]]
    out['labelcounts']={k:np.bincount([rr[i]['gold']for i in l[k]],minlength=11).tolist()for k in ['tr','ts']}
    f=np.load(I/'fit1/y.npy')[0]
    out['trainWinners']=np.bincount(f.argmax(1),minlength=11).tolist()
    out['trainingMargin']=np.quantile(-np.diff(np.sort(f)[:,[-1,-2]],axis=1),[.25,.5,.75]).tolist()
    y0=np.load(I/'alias1/y.npy').astype('d')
    err=(y0-y0[0]).var(axis=2).reshape(6,-1,2).mean(axis=2)
    groups=defaultdict(lambda:defaultdict(list))
    for j,(i,k) in enumerate(d['pairs']):groups[rr[i]['group']][rr[i]['genus']].append(j)
    totals=np.mean([np.mean([err[:,n].mean(1) for n in g.values()],0)for g in groups.values()],0)
    out['alias']=float(1-totals[3]/totals[4])
    assert abs(out['alias']-read(I/'alias1/summary.json')['sets']['all']['gain'][0])<1e-6
    write(I/'audit.json',out)
if __name__=='__main__':main()
