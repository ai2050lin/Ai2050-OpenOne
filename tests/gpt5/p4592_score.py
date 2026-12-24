from p4592_tables import *
def checkseal():
    d=verify92('test1');p=jsonread(d.parent/'offline_plan.json')
    check(D/'seal.json',p['design']['seal'])
    s=jsonread(D/'seal.json');need(s['time']<jsonread(d/'index.json')['start'],'timing')
    check(D/'dev1/local/index.json',s['dev']);check(D/'pred.npz',s['pred']);check(D/'models.md',s['models'])
    for f,k in [('seal','code'),('tables','tables')]:check(Path(__file__).with_name('p4592_'+f+'.py'),s[k])
def score(free=False):
    y,orig,fam,_=tables('test',free)
    delta=cent(y-orig[:,None,None])
    p=np.load(D/'pred.npz')
    wt=weights9(fam[::2]);need(len(set(fam))==24,'families')
    truth=y.argmax(-1);changed=(truth!=orig.argmax(-1)[:,None,None])
    report={'changed':int(changed.sum()),'n':int(changed.size),'methods':{}}
    losses={};tests={};simple=['zero','role','lex','A']
    err=lambda x:(x*x).reshape(24,-1).mean(1)
    other=np.array([0,1,1,0,0,1])
    cross=(other[:,None]!=other[None,:])
    for name in p.files:
        z=p[name]
        loss=z-delta
        losses[name]=dict(total=err(loss),inter=err(dc(loss)),four=err(loss[:,2:,2:]),fourInter=err(dc(loss[:,2:,2:])),cross=err(loss[:,cross]),crossInter=err(dc(loss)[:,cross]))
        top=(z+orig[:,None,None]).argmax(-1)
        wrong=top!=truth
        report['methods'][name]=dict(correct=int((~wrong).sum()),recovered=int((changed&~wrong).sum()),misled=int((~changed&wrong).sum()),predChanges=int((top!=orig.argmax(-1)[:,None,None]).sum()))
    perm=np.random.default_rng(4592).choice([-1.,1.],(100000,24))
    def pv(x):
        return float((1+(np.abs(perm@x)>=abs(x.sum())-1e-10).sum())/(len(perm)+1))
    for m in losses:
        for k,e in losses[m].items():
            baseline=np.stack([wt@losses[o][k]for o in simple])
            comp=dict(mse=float(e.mean()),best=simple[baseline[:,0].argmin()],vsBest=ci(1-(wt@e)/baseline.min(0)),vsZero=ci(1-(wt@e)/baseline[0]))
            report['methods'][m][k]=comp
            if k in ('total','inter')and m in ('B1','B2','C'):
                tests[m+k]=dict(p=max(pv(losses[o][k]-e)for o in simple),ci=comp['vsBest'])
                if m=='C':
                    tests['CvsS'+k]=dict(p=pv(losses['static'][k]-e),ci=ci(1-(wt@e)/(wt@losses['static'][k])))
        r=report['methods'][m]
        print(m,*(np.round(r[k]['vsBest'],4) for k in ('total','inter')),r['recovered'],r['misled'])
    prev=0.
    for i,k in enumerate(sorted(tests,key=lambda u:tests[u]['p'])):
        x=tests[k];x['holm']=prev=max(prev,min(1.,(len(tests)-i)*x['p']))
        x['passed']=bool(x['holm']<.05 and x['ci'][1]>0)
    print('changes',report['changed'],'tests',{k:round(t['holm'],4)for k,t in tests.items()})
    report['comparison']=tests
    tag='free' if free else 'equal'
    save(D/(tag+'Score.json'),report)
    np.savez(D/(tag+'Loss.npz'),**{m+'_'+k:v for m,l in losses.items()for k,v in l.items()})
if __name__=='__main__':
    checkseal()
    for mode in [False,True]:score(mode)
