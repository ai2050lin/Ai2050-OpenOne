from p4754_sources import *
from p4754_words import *
C=640
N=C+512
ARMS='clean noTerm noUse noIgnore noAll ctrlHeads delete mean e0 h8 h14 shuffle self wording frame both direction size onlyS onlyU routeTrue routePred wordU frameU'.split()
def bank():
    rows=[]
    prevwords=[r['name']for r in read(prev/'rows.json')[:512:4]]
    fresh=[w.replace('_',' ') for w in objects.split()]
    assert len(set(fresh))==128 and not(set(fresh)&set(prevwords))
    def add(w,txt,a,r,b=None,**kw):
        def find(x):return [txt.index(x),txt.index(x)+len(x)]
        spans=dict(N=find(' '+w),R=find(' '+r),I=find(' '+b)if b else [0,0])
        rows.append(dict(id=len(rows),name=w,task=a,text=txt,spans=spans,**kw))
    def attr(f):
        for j,w in enumerate(fresh+prevwords):
            for a in (range(4)if j<128 else [2]):
                q=[tasks[:4],['usual hue','typical form','surface feel','kind of thing']][f%2][a]
                text=['Term: '+w+'\nProperty: '+q+'\nAnswer:','Subject: '+w+'\nThe '+q+' is'][f//2]
                add(w,text,a,q,frame=f,cl=j%128//4,pool='new'if j<128 else'bridge')
    attr(0)
    for neutral in [False,True]:
        for j,line in enumerate(families.splitlines()):
            c,d,w,a,b,v,m,n=line.split()
            assert len(set([a,b,m,n]))==4 and not {c,d}&{a,b,m,n}
            for identity in range(1 if neutral else 2):
                item='it' if neutral else [w,v][identity]
                for far in range(2):
                    for order in range(2):
                        for role in range(2):
                            q,s=[c,d][::1-2*role]
                            use='Use: '+q+'\n';ignore='Ignore: '+s+'\n'
                            gap='---\n---\n---\n'
                            txt='Term: '+item+'\n'+gap*(1-far)+(''.join([use,ignore][::1-2*(order^role)]))+gap*far+'One word:'
                            add(item,txt,4,q,s,family=j,identity=identity,far=far,order=order,role=role,candidates=[a,b,m,n],pool='it'if neutral else 'sense')
    for f in [1,2,3]:attr(f)
    assert len(rows)==N+256+C*3
    return rows
def prepare():
    rows=bank();write(R/'rows.json',rows)
    for tag in MODELS:
        tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
        words=sorted(set(sum([r.get('candidates',[])for r in rows],[])))
        cols=[tok.encode(' '+w,add_special_tokens=False).ids for w in words]
        print(tag,'multi',[w for w,c in zip(words,cols)if len(c)!=1])
        assert all(len(c)==1 for c in cols)
        data=[]
        for r in rows:
            x=tok.encode(r['text'])
            u={k:[i for i,(l,h)in enumerate(x.offsets)if h>a and l<b]for k,(a,b) in r['spans'].items()}
            assert u['N'] and u['R'] and not set(u['N'])&set(u['R'])
            assert max(sum(u.values(),[]))<len(x.ids)-1
            if r['task']==4:assert all(len(v)==1 for v in u.values()),(r,u)
            data.append(dict(ids=x.ids,end=len(x.ids)-1,**u))
        for i in range(C,N+256,8):
            g=data[i:i+8]
            assert len(set(v['end']for v in g))==1 and len({v['N'][0]for v in g})==1
            for a,b in zip(g[:4],g[4:]):
                assert a['R'][0]-b['R'][0]==a['I'][0]-b['I'][0]>0
            for a,b in zip(g[::2],g[1::2]):
                assert a['R']==b['I']and a['I']==b['R']
                assert sorted(a['ids'])==sorted(b['ids'])
        print(tag,len(rows),max(len(x['ids'])for x in data),data[C],data[C+4])
        write(R/(tag+'.json'),dict(rows=data,cols=cols,words=words,groups=groups(tag),model=describe(tag),arms=ARMS))
if __name__=='__main__':
    if 'seal' in sys.argv:
        files=[*src.glob('p4754*.py'),*R.glob('*.json'),R/'protocol.md',src/'p4726_run.py',src/'p4747_run.py',src/'p4732_run.py',src/'p4667_run.py']
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:prepare()
