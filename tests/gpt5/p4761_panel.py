from p4761_sources import *
from p4761_words import new,old
from p4760_words import data
A=['clean']+['p'+v+'g'+w for v,w in ['00','KK','VV','BB']+[(v,w)for v in '0KVB'for w in '0KVB'if v!=w]]+'same syn foil random minusSyn minusFoil smallSyn smallFoil smallNegSyn smallNegFoil replay'.split()
N=96
free=[(A.index(a),np.arange(N))for a in 'clean p0g0 pBgB pBg0 p0gB same syn foil random'.split()]
def rows():
    prev={l.split('|')[0]:l.split('|')[:7]for l in data.splitlines()}
    seen=set(prev)|{r['word'].lower()for r in read(P/'p4759'/'rows.json')}
    out=[]
    for i,line in enumerate(new.splitlines()+old.splitlines()):
        items=line.split('|')
        if i>=32:items=prev[items[0]]+items[1:]
        w,a,b,c,d,m,n,u,v,l,r=items
        assert (i>=32 or w not in seen) and not set((a+' '+b).lower().split())&set((c+' '+d).lower().split()),w
        for j,(topic,don,syn,foil) in enumerate([(c,a,u,v),(d,b,l,r)]):
            ds=[f'When discussing {ctx}, the word {word} means' for word in [w,syn,foil]for ctx in (don,'everyday English')]
            out.append(dict(f=i,i=2*i+j,word=w,scene=topic,sense=j,syn=syn,foil=foil,donor=don,contexts=ds,text=f'In {topic}, the word {w} means',defs=[' '+x+'.'for x in ([m,n]if not j else [n,m])]))
    assert len(set(r['word']for r in out))==48
    return out
def build():
    rr=rows();write(R/'rows.json',rr)
    for k,f in MODELS.items():
        tok=Tokenizer.from_file(str(f/'tokenizer.json'));tr=[]
        for r in rr:
            enc=lambda x:tok.encode(x).ids
            ids=enc(r['text']);ds=list(map(enc,r['contexts']))
            assert tok.decode(ids[-2:-1]).strip()==r['word']
            for a,b in zip(ds[::2],ds[1::2]):
                assert len(a)==len(b) and a[-2:]==b[-2:] and a[-1]==ids[-1] and not set(a[-7-(len(a)-len(ds[0])):-5-(len(a)-len(ds[0]))])&set(ids[-7:-5]),(k,r,a,b,ids)
            defs=[]
            for q in r['defs']:
                z=enc(r['text']+q);assert z[:len(ids)]==ids
                defs.append(z[len(ids):])
            tr.append(dict(ids=ids,ds=ds,defs=defs))
        assert len({len(a['ids'])for a in tr})==1
        L=max(len(z)for a in tr for z in a['defs'])
        assert max(len(z)for a in tr for z in a['ds'])<=len(tr[0]['ids'])+L-1
        write(R/f'{k}.json',dict(rows=tr,model=describe(k),L=L,arms=A,cols=[[tr[0]['ids'][-1]]]))
        print(k,N,len(tr[0]['ids']),tr[0],L)
if __name__=='__main__':
    if 'seal'in sys.argv:
        files=[*src.glob('p4761*.py'),*R.glob('*.json'),R/'protocol.md',*[src/f for f in ['p4760_panel.py','p4760_sources.py','p4760_words.py','p4759_run.py','p4759_panel.py','p4755_retry.py','p4747_run.py','p4732_run.py','p4667_run.py','p4612_base.py','p4609_stream.py','research_models.py']]]
        assert not (R/'seal.json').exists()and(R/'verified.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:build()
