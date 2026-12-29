from p4755_sources import *
from p4755_words import pairs
E=1024
N=E+512
BASE=np.array([i for i in range(E) if i%16<4],dtype=int)
ARMS='clean A B AB other fixAtt fixMLP fixBoth erase mean p14 pDam clean16 delta16 joint16 joint256 shuffled256 random256 oracle256 self'.split()
FULL=[0,1,2,3,6,12,14,15,16,18]
def panel():
    rows=[];data=[line.split('|') for line in pairs.splitlines()]
    assert len(data)==32 and len(set(q[i]for q in data for i in [2,5]))==64
    def one(f,item,inner,tail,order,role,kind,cand):
        a,b,w,d,e,v,h,l=data[f];names=[w,v]
        r,s=[a,b][::1-2*role];u=names[item]if kind!='it' else 'it'
        short=' short';mod=' clearly'
        # Phrases move. Each order/role pair has precisely the same token multiset.
        i,j=[a,b][::1-2*order];vb,vc=['covers','excludes'][::1-2*(role^order)]
        text='This'+short*(1-tail)+' report'+mod*(1-inner)+' '+vb+' '+i+' and'+mod*inner+' '+vc+' '+j+'. In this'+short*tail+' report, the word '+u+' means a'
        spans={}
        for key,q in [('N',u),('R',r),('I',s)]:
            pos=text.rindex(' '+q) if key=='N' else re.search(' '+q+r'\b',text).start()
            spans[key]=[pos,pos+1+len(q)]
        endings=[d,e,h,l]
        ans=' '+endings[cand]+'.'
        rows.append(dict(id=len(rows),kind=kind,f=f,item=item,inner=inner,tail=tail,order=order,role=role,name=u,task=4,
                         text=text,span=spans,cand=cand,gold=item*2+role,answer=ans,options=endings))
    for kind in ['main','alternate','it','other']:
        for f in range(32):
            for item in [0,1]:
                for gap in (range(4) if kind in ('main','alternate')else [0]):
                    for order in range(2):
                        for role in range(2):
                            for cand in ([item*2] if kind=='main' else [item*2+1] if kind=='alternate' else [item*2,item*2+1] if kind=='it' else [2-2*item,3-2*item]):
                                one(f,item,gap//2,gap%2,order,role,kind,cand)
        if kind=='main':
            for i,r in enumerate(read(prior/'rows.json')[:512]):
                rows.append(dict(id=len(rows),kind='attr',f=i//16,item=i%16//4,task=r['task'],text=r['text'],span=r['spans'],name=r['name'],answer=''))
    assert len(rows)==N+E+1024
    return rows
def prepare():
    rows=panel();write(R/'rows.json',rows)
    for k in MODELS:
        tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'));data=[]
        for r in rows:
            p=tok.encode(r['text']);a=tok.encode(r['text']+r['answer'])
            assert a.ids[:len(p.ids)]==p.ids and a.ids
            suf=a.ids[len(p.ids):]
            mask={q:[j for j,(l,h) in enumerate(p.offsets)if h>x and l<y]for q,(x,y) in r['span'].items()}
            if r['kind']!='attr':assert all(len(v)==1 for v in mask.values()),(k,r['text'],mask)
            data.append(dict(ids=p.ids+suf[:-1],end=len(p.ids)-1,suffix=suf,**mask))
        for i in range(0,E,16):
            s=data[i:i+16]
            assert len({h['end'] for h in s})==1 and len({h['N'][0] for h in s})==1
            for h in s:
                assert sorted(h['ids'][:h['end']+1])==sorted(s[0]['ids'][:h['end']+1])
            for j in range(16):
                assert s[j]['R']==s[j^1]['I']
                zz=sorted(s[j]['R']+s[j]['I'])
                assert zz[1]-zz[0]==3+j//8 and zz[1]==max(s[0]['R']+s[0]['I'])-j//4%2
        assert len(set(r['end'] for r in data[:E]))==1
        gr=groups(k)
        u=np.load(old/k/'units.npz')
        rank=np.argsort(-np.max(u['scores']/np.maximum(1.e-9,u['scores'].max(1,keepdims=True)),axis=0)).tolist()
        gr['big']=list(dict.fromkeys(sum(gr['S']+gr['U'],[])+rank))[:256]
        a=np.load(old/k/'profiles.npz')['attrFit'][gr['block']]
        gr['alt']=np.argsort(-np.linalg.norm(a,axis=0)).tolist()[8:16]
        words=sorted(set(h['suffix'][0]for h in data if h['suffix']))
        print(k,len(rows),data[0],max(len(r['ids'])for r in data),len(words))
        write(R/(k+'.json'),dict(rows=data,model=describe(k),groups=gr,cols=[[v]for v in words],arms=ARMS,full=FULL))
if __name__=='__main__':
    if 'seal' in sys.argv:
        files=[*src.glob('p4755*.py'),*R.glob('*.json'),R/'protocol.md',src/'p4726_run.py',src/'p4747_run.py',src/'p4732_run.py',src/'p4667_run.py',src/'p4754_predict.py']
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:prepare()
