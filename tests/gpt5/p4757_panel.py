from p4757_sources import *
from p4757_words import pairs
F=48
N=4*F
TRAIN=16*4
C=128
A='clean early late both control prompt joint new p14 receiver reverse shuffle random true half double'.split()
def panel():
    rr=[];lines=[w.split('|') for w in pairs.splitlines()]
    for mode in ['own','wrong','it']:
        for c in [0,1]:
            for f,(w,a,b,d,e) in enumerate(lines):
                for frame in [0,1]:
                    for role,scene in enumerate([a,b]):
                        word={'own':w,'wrong':lines[f^1][0],'it':'it'}[mode]
                        text=[f'In a story about {scene}, the term {word} means a',f'In a report on {scene}, the word {word} denotes a'][frame]
                        end=' particular '+[d,e][c]+'.'
                        rr.append(dict(id=len(rr),f=f,mode=mode,role=role,frame=frame,scene=scene,word=word,target=w,text=text,cand=c,answer=end))
    names={r['word']for r in rr[:N]}
    assert len(rr)==6*N and len(names)==F and not names.intersection(r['word']for r in read(prior56/'rows.json'))
    return rr
def build():
    rr=panel();write(R/'rows.json',rr)
    for k,folder in MODELS.items():
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'));items=[]
        for i,r in enumerate(rr):
            ids=tok.encode(r['text']).ids;allids=tok.encode(r['text']+r['answer']).ids
            suff=allids[len(ids):]
            assert len(suff)==3 and allids[:len(ids)]==ids,(k,r,allids)
            assert tok.decode(ids[-3:-2]).strip()==r['word']
            assert tok.decode(ids[-8:-6]).strip()==r['scene']
            items.append(dict(ids=allids[:-1],q=len(ids)-1,suffix=suff))
        assert len({r['q']for r in items})==1
        for i in range(N):
            assert items[i]['ids'][:-1]==items[i+N]['ids'][:-1]
            assert items[i]['suffix'][1]!=items[i+N]['suffix'][1]
            assert items[i]['ids'][:-5]==items[i+2*N]['ids'][:-5]
        D=describe(k)['blocks'];cols=sorted({r['suffix'][1]for r in items})
        write(R/(k+'.json'),dict(end=[tok.encode(',',add_special_tokens=False).ids[0],items[0]['suffix'][2]],rows=items,model=describe(k),arms=A,cols=[[v]for v in cols],layers=[D-7,D-3]))
        print(k,len(rr),items[0],len(cols))
if __name__=='__main__':
    if 'seal' in sys.argv:
        files=[*src.glob('p4757*.py'),*R.glob('*.json'),R/'protocol.md',*[src/f for f in ['p4755_retry.py','p4747_run.py','p4732_run.py','p4667_run.py','p4754_predict.py','p4612_base.py','p4609_stream.py','research_models.py']]]
        assert not(R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:build()
