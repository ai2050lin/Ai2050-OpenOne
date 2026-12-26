from p4632_base import *
def ci(x,alpha=.05):
    x=np.asarray(x,float)
    if not len(x):return None
    if len(x)==1:return [float(x[0]),None,None]
    return [float(x.mean()),*np.quantile(x[np.random.default_rng(4632).integers(len(x),size=(5000,len(x)))].mean(1),[alpha/2,1-alpha/2]).tolist()]
def collect(stage,data):
    f=done32(stage)
    y=np.load(f/'y.npy').astype(float)
    ret={};start=0
    for i in read(f/'idx.json'):
        p=data[i];n=len(p['names'])
        ret[i]=y[start:start+2*n,ranges(p['k'])].reshape(2,n,-1)
        start+=2*n
    assert start==len(y)
    return ret
def ok(y,p,dual):
    return y.shape[1]>=1+dual and (y[:,:1+dual].argmax(-1)==p['gold']).all()
def freeze():
    assert not (D/'freeze.json').exists()
    data=read(D/'pool.json');y=collect('screen1',data)
    bins=defaultdict(list);sel=set();sets={}
    for i,p in enumerate(data):bins[p['k'],p['genus']].append(i)
    for k,dual,eq in [(0,0,0),(0,1,0),(1,0,0),(2,0,0),(0,1,1),(0,0,1)]:
        tag=f'{k}{dual}{eq}'
        choices={};allpairs=[];passing=[]
        for (t,g),ix in bins.items():
            if k!=t:continue
            passing.extend(i for i in ix if ok(y[i],data[i],dual))
            pairs=sorted([(a,b)for a,b in combinations(ix,2) if (data[a]['gold']==data[b]['gold'])==eq and all(len(data[i]['names'])>dual for i in [a,b])],key=key)
            if pairs:
                q=[ab for ab in pairs if all(ok(y[i],data[i],dual) for i in ab)]
                choices[g]=dict(count=len(pairs),qualified=q,control=pairs[0])
                sel.update(pairs[0])
                for ab in q:sel.update(ab)
                allpairs.extend(q)
        sets[tag]=dict(groups=choices,qualifiedNames=len(set(passing)))
        print(tag,len(choices),len(set(passing)),len(allpairs),sum(bool(x['qualified'])for x in choices.values()))
    print('objects',len(sel))
    write(D/'freeze.json',dict(ids=sorted(sel),sets=sets,screen=sha(D/'screen1/done.json'),script=sha(Path(__file__))))
def analyze():
    data=read(D/'pool.json');f=read(D/'freeze.json')
    assert f['script']==sha(Path(__file__))
    y=collect('confirm1',data);ys=collect('screen1',data)
    res={};facts=[]
    for tag,panel in f['sets'].items():
        k,dual,eq=map(int,tag)
        one=[];controls=[];passed=[];total=0;poolcount=0
        for g,x in panel['groups'].items():
            good=lambda ab:all(ok(y[i],data[i],dual)for i in ab)
            controls.append(good(x['control']))
            poolcount+=x['count']
            if not x['qualified']:continue
            total+=len(x['qualified'])
            one.append(good(x['qualified'][0]))
            passed.append(False)
            for ab in x['qualified']:
                if good(ab):
                    passed[-1]=True
                    facts.append(dict(tag=tag,genus=g,first=ab==x['qualified'][0],ids=ab,objects=[dict(name=data[i]['names'],target=data[i]['gold'],source=data[i]['id'],strong=data[i]['strong'],top=np.concatenate([ys[i],y[i]]).argmax(-1).tolist())for i in ab]))
        res[tag]=dict(groups=len(controls),pairs=poolcount,screen_pairs=total,screen_groups=len(one),screen_names=panel['qualifiedNames'],first_pass=int(sum(one)),accept=ci(one),control=ci(controls),all_pass=sum(r['tag']==tag for r in facts),any_pass=int(sum(passed)))
        print(tag,res[tag])
    write(D/'facts.json',dict(labels=[hues,['alternate','opposite'],['simple','compound']],stats=res,facts=facts))
if __name__=='__main__':
    check_write(D,1<<30)
    freeze() if len(sys.argv)==1 else analyze()
