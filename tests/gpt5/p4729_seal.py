from p4729_model import *
from p4728_late import directions
def selection():
    seen=[u for j in [4727]for p in read(P/f'p{j}/pairs.json')for u in p['pair']]+sum(read(prev28/'groups.json'),[])+read(prev27/'extra.json')
    omit={s.lower()for u in seen for s in [u['n'],u.get('alias')]if s}
    pool=collections.defaultdict(list);cnt=collections.Counter()
    clue=lambda n:any(w in n.lower()for w in vocab+['gold','violet','grey','lilac','rose','scarlet','cream','autumn','silver','crimson'])
    for i,x in enumerate(csv.DictReader(case.open(encoding='utf-8-sig')),2):
        n=x['taxon']
        if not valid(n)or clue(n)or x['ok']!='True'or x['altConflict']!='False'or x['partConflict']!='False'or x['color']not in colors or x['family']in ('Pinaceae','Cupressaceae','Osmundaceae','Thelypteridaceae'):continue
        c=next((s for s,u,l in json.loads(x['aliases']) if u=='common' and s.isascii() and not clue(s)and 2<len(s)<=38),None)
        if not c:continue
        cnt[c.lower()]+=1
        if {n.lower(),c.lower()}&omit:continue
        pool[n.split()[0]].append(dict(n=n,alias=c,id=i,family=x['family'],gold=x['color']))
    bins=collections.defaultdict(list)
    tokens=[Tokenizer.from_file(str(f/'tokenizer.json'))for f in MODELS.values()]
    cache={}
    def ids(x):
        if x not in cache:cache[x]=[t.encode(x,add_special_tokens=False).ids for t in tokens]
        return cache[x]
    def cost(p):
        a,b=p
        overlap=sum(bool(set(u)&set(v))for x in p for u,v in zip(ids(x['n']),ids(x['alias'])))
        dist=sum(abs(len(u)-len(v))for f in ('n','alias')for u,v in zip(ids(a[f]),ids(b[f])))
        return overlap,dist,key('4728'+a['n']+b['n'])
    for g,items in pool.items():
        opts=[(a,b)for a,b in itertools.combinations([u for u in items if cnt[u['alias'].lower()]==1],2)if a['gold']==b['gold']]
        if not opts:continue
        pair=min(opts,key=cost)
        bins[pair[0]['gold']].append(sorted(pair,key=lambda u:key('side'+u['n'])))
    old={u['n'].split()[0] for p in read(prev27/'pairs.json') for u in p['pair']}
    old.update(u['n'].split()[0]for u in read(prev27/'extra.json')+sum(read(prev28/'groups.json'),[]))
    groups=[]
    for pairs in bins.values():
        pairs.sort(key=lambda p:(p[0]['n'].split()[0] in old,key('4729'+p[0]['n'])))
        groups.extend(a+b for a,b in zip(pairs[::2],pairs[1::2]))
    fresh=[all(u['n'].split()[0]not in old for u in g)for g in groups]
    print('groups',len(groups),'new genera',sum(fresh))
    return groups,fresh
def freeze(tag,gs):
    d=prev27/tag
    x=directions(d/'source.npz')
    z=np.load(d/'joint.npy')[0].astype(float)
    r=center(((z[1:9:2]-z[2:9:2])/2)[...,words])
    r=r.reshape(4,250,2,2,2,15).transpose(1,0,2,3,4,5)
    length=np.load(d/'source.npz')['length']
    r=r/length.reshape(250,1,1,1,1,1)
    A=x.reshape(1000,-1);y=r.mean((2,3)).reshape(1000,-1)
    W=A.T@np.linalg.solve(A@A.T+.75*np.eye(1000),y)
    u,sig,v=np.linalg.svd(W,full_matrices=False)
    U=u[:,sig>sig[0]*1e-8]
    tr=directions(prev28/tag/'source0.npz')@W
    r=tr.reshape(512,4,2,15).transpose(0,2,1,3)
    err=abs(shape(r@r.swapaxes(-1,-2))-np.load(prev28/tag/'privileged0.npy')).max()
    print(tag,err,U.shape,np.median(length))
    assert err<1e-7 and U.shape[1]==28
    np.savez(R/f'{tag}_W.npz',W=W,U=U,train=tr,L=np.median(length),sv=sig,fixed=np.load(prev28/f'{tag}_fixed.npy'))
    source=read(prev28/f'{tag}.json')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    train=[u for u in source['rows'][:2048]if u['form']=='n']
    rows=[]
    for i,g in enumerate(gs):
        for j,obj in enumerate(g):
            for form in ['n','alias']:
                stem='United States.\nPlant name:\n'
                pre=tok.encode(stem+obj[form]).ids
                for q,ask in enumerate(['flower color','flowering season']):
                    text=stem+obj[form]+'\nReported '+ask+':'
                    ids=tok.encode(text).ids
                    assert ids[:len(pre)]==pre and len(ids)==len(pre)+6
                    rows.append(dict(i=i,side=j,form=form,q=q,text=text,ids=ids,lo=len(tok.encode(stem).ids),end=len(pre)))
    assert len(set(tuple(v['ids'])for v in rows+train))==len(rows)+len(train)
    write(R/f'{tag}.json',dict(rows=rows,train=train,cols=source['cols'],model=describe(tag)))
if __name__=='__main__':
    check_write(R,10<<30)
    assert not (R/'seal.json').exists()
    assert read(R/'verified.json')=={**read(P/'p4697/snapshots.json'),**read(prev27/'final.json'),**read(prev28/'final.json')}
    gs,fresh=selection()
    write(R/'groups.json',gs);write(R/'fresh.json',fresh)
    for tag in MODELS:freeze(tag,gs)
    if 'prepare' not in sys.argv:
        lst=[case,*R.glob('*.json'),*R.glob('*.npz'),R/'protocol.md',*R.parent.parent.glob('p4729*.py')]
        lst.extend(ROOT/f for f in read(prev28/'seal.json')if f.endswith(('.py','.npy','.npz')))
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in lst})
        print('sealed',time.strftime('%F %T'))

