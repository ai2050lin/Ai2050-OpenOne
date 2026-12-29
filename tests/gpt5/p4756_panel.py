from p4756_sources import *
from p4756_words import pairs
F=48
N=8*F
TRAIN=16*8
C=128
A='clean early late both control fixAtt fixMLP fixBoth p14 receiver reverse shuffle random true half double'.split()
def panel():
    rr=[]
    for mode in ['own','wrong','it']:
        for c in [0,1]:
            for f,line in enumerate(pairs.splitlines()):
                a,b,w,d,e,v,g,h=line.split('|')
                for name in [0,1]:
                    for frame in [0,1]:
                        for role,scene in enumerate([a,b]):
                            target=[w,v][name];word='it' if mode=='it'else [w,v][name^(mode=='wrong')]
                            text=[f'In an article about {scene}, the word {word} refers to a',f'In a story about {scene}, the term {word} usually means a'][frame]
                            end=' '+[[d,e],[g,h]][name][c]+'.'
                            rr.append(dict(id=len(rr),f=f,mode=mode,role=role,frame=frame,scene=scene,word=word,target=target,text=text,cand=c,answer=end))
    assert len(rr)==6*N and len(set(r['word']for r in rr[:N]))==96
    return rr
def build():
    rr=panel();write(R/'rows.json',rr)
    for k,folder in MODELS.items():
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'));items=[]
        for i,r in enumerate(rr):
            ids=tok.encode(r['text']).ids;allids=tok.encode(r['text']+r['answer']).ids
            suff=allids[len(ids):]
            assert len(suff)==3 and allids[:len(ids)]==ids,(k,r,allids)
            assert tok.decode(ids[-4:-3]).strip()==r['word']
            assert tok.decode(ids[-9:-7]).strip()==r['scene']
            items.append(dict(ids=allids[:-1],q=len(ids)-1,suffix=suff))
        assert len({r['q']for r in items})==1
        for i in range(N):
            assert items[i]['ids'][:-2]==items[i+N]['ids'][:-2]==items[(i^4)+2*N]['ids'][:-2]
            assert items[i]['suffix'][0]!=items[i+N]['suffix'][0],rr[i]
        D=describe(k)['blocks'];cols=sorted({r['suffix'][0]for r in items})
        write(R/(k+'.json'),dict(rows=items,model=describe(k),arms=A,cols=[[v]for v in cols],layers=[D-7,D-3]))
        print(k,len(rr),items[0],len(cols))
if __name__=='__main__':
    if 'seal' in sys.argv:
        files=[*src.glob('p4756*.py'),*R.glob('*.json'),R/'protocol.md',*[src/f for f in ['p4755_retry.py','p4747_run.py','p4732_run.py','p4667_run.py','p4754_predict.py','p4612_base.py','p4609_stream.py','research_models.py']]]
        assert not(R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:build()
