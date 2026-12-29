from p4753_sources import *
from p4753_material import extra,new
ARMS='natural noName noCue noBoth otherHeads noS noU noSU ctrlS ctrlU rescueS rescueU rescueSU wrongSU self routeSU routeWrong'.split()
C=512
N=C+512
def bank():
    rows=[]
    more=extra.replace('spruce_tree birch_tree','larch baobab').replace('nightstand_table','recliner').replace('airplane_glider helicopter_drone balloon_aircraft propeller_plane','sailplane gyrocopter ultralight propeller_plane').replace('dishwasher_machine','air_conditioner').replace('drum_container','canister').replace('volleyball_game','rowing')
    def add(w,name,kind,rel,pattern,**kw):
        text=pattern.replace('@',name)
        i=pattern.index('@')if name else 0;j=text.index(rel) if kw.get('front') else text.rindex(rel)
        rows.append(dict(id=len(rows),w=w,name=name,kind=kind,rel=rel,text=text,Nchar=[i,i+len(name)],Rchar=[j,j+len(rel)],**kw))
    pairs='pear samsung cash shore owl ball duck bulldozer rat keyboard otter signature winter wire thumb oak hour fig cliff piano trout drum stadium noise growl branch honey congestion sunlight mass necklace phone'.split()
    amb=[z.split() for z in new.splitlines()]+[[w,a,b,x,pairs[2*i],c,d,y,pairs[2*i+1]] for i,(w,a,b,x,c,d,y) in enumerate(senses()[:16])]
    for kind in ['main','true','alt','foilA','foilB','it','omit']:
        if kind in ['main','alt']:
            f=int(kind=='alt')
            for cl,line in zip(dict.fromkeys(c for c,w in lexicon()),more.splitlines(),strict=True):
                for v in line.split():
                    w=v.replace('_',' ')
                    for a,rel in enumerate([tasks[:4],['usual hue','typical form','surface feel','kind of thing']][f]):
                        add(w,w,kind,rel,['Term: @\nProperty: '+rel+'\nAnswer:','Subject: @\nThe '+rel+' is'][f],task=a,cl=cl,f=f)
        else:
            for n,(w,a,b,x,wa,c,d,y,wb) in enumerate(amb):
                for f in range(2):
                    for front in [False,True]:
                        for h,q in enumerate([[a,c],[b,d]][f]):
                            assert q not in [x,y]
                            name=dict(true=w,foilA=wa,foilB=wb,it='it',omit='')[kind]
                            u,v='Hint: '+q,'Term: @'
                            pattern=(u if not name else '\n'.join([u,v]if front else [v,u]))+'\nSense:'
                            add(w,name,kind,q,pattern,task=4,cl='new'if n<48 else'old',f=f,front=front,candidates=[x,y],target=h)
    assert len(rows)==3584 and len(set(r['w'] for r in rows[:C]))==128
    assert not set(w for c,w in lexicon())&set(r['w'] for r in rows[:C])
    return rows
def groups(tag):
    root=old/tag;u=np.load(root/'units.npz');a=np.load(root/'profiles.npz')['attrFit']
    j=int(8+np.linalg.norm(a,axis=(1,2))[8:-4].argmax())
    ix=u['ids'][:4].tolist();cnt=collections.Counter(sum(ix,[]))
    S=[[v for v in g if cnt[v]>1][:8]for g in ix]
    U=[[v for v in g if cnt[v]==1][:8]for g in ix]
    S.append(sorted([v for v in cnt if cnt[v]>1],key=lambda v:(-cnt[v],sum(g.index(v) if v in g else 32 for g in ix)))[:8])
    U.append(sum([g[:2]for g in U],[]))
    active=[]
    for ss,uu in zip(S,U):
        assert len(set(ss+uu))==16
        used=set(u['ids'].flatten());v=[]
        for h in ss+uu:
            f=next(int(i) for i in np.argsort(abs(u['rms']-u['rms'][h])) if i not in used)
            v.append(f);used.add(f)
        active.append(v)
    heads=np.argsort(-np.linalg.norm(a[j],axis=0)).tolist()
    return dict(block=j,heads=heads[:4],other=heads[4:8],S=S,U=U,active=active)
def prepare():
    rows=bank();write(R/'rows.json',rows)
    for tag in MODELS:
        t=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
        words=sorted(set(base[:11]+sum([r.get('candidates',[])for r in rows],[])))
        cols=[t.encode(' '+w,add_special_tokens=False).ids for w in words]
        assert all(len(x)==1 for x in cols) and len(set(sum(cols,[])))==len(cols)
        data=[]
        for r in rows:
            tok=t.encode(r['text'])
            def span(q):
                l,h=r[q+'char'];return [i for i,(a,b)in enumerate(tok.offsets)if a<h and b>l]
            n,g=span('N'),span('R')
            assert (n or not r['name']) and g and not set(n)&set(g) and max(n+g)<len(tok.ids)-1
            data.append(dict(ids=tok.ids,N=n,R=g,end=len(tok.ids)-1))
        gr=groups(tag)
        print(tag,max(len(r['ids'])for r in data),gr['block'],gr['heads'],len(words))
        write(R/(tag+'.json'),dict(rows=data,groups=gr,words=words,cols=cols,model=describe(tag),arms=ARMS))
if __name__=='__main__':
    if 'seal' in sys.argv:
        files=[*src.glob('p4753*.py'),*R.glob('*.json'),R/'protocol.md',src/'p4752_panel.py',src/'p4667_run.py']
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:prepare()
