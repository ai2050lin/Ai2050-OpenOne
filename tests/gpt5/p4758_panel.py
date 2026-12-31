from p4758_sources import *
from p4758_words import pairs
F=64
N=F*8
tr=np.where((np.arange(N)<128)&(np.arange(N)%8<4))[0]
hold=np.arange(128,N)
test=hold[hold%8>=4]
A='clean early late both active new word scene reverse true hs0 hs8 hs14 receiver half double neg shift rand shiftHalf randHalf shiftDouble randDouble shiftNeg randNeg'.split()
choices=[3,14,13,15,16]
shifts=[3,19,17,21,23]
noise=[3,20,18,22,24]
def rows():
    out=[]
    for f,line in enumerate(pairs.splitlines()):
        a,b,w,d,e,v,g,h=line.split('|')
        for frame in (0,1):
            for wi,word in enumerate((w,v)):
                for si,scene in enumerate((a,b)):
                    prompt=[f'In books about {scene}, the term {word} refers to a type of',f'When discussing {scene}, people often use {word} to mean a kind of'][frame]
                    out.append(dict(f=f,word=word,scene=scene,prompt=prompt,frame=frame,wi=wi,si=si,answers=[[d,e],[g,h]][wi][si].split()))
    return out
def build():
    rr=rows();assert len(rr)==N
    assert len({v['word'].lower()for v in rr})==2*F
    for i,r in enumerate(rr):
        assert len(set(sum([rr[i^j]['answers']for j in range(4)],[])))==8,(i,r)
    write(R/'rows.json',rr)
    for k,folder in MODELS.items():
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'));data=[];cols=set()
        for i,r in enumerate(rr):
            ids=tok.encode(r['prompt']).ids
            words=[tok.encode(' '+x,add_special_tokens=False).ids for x in r['answers']]
            assert all(len(x)==1 for x in words)
            answers=[x[0]for x in words];cols.update(answers)
            assert all(tok.encode(r['prompt']+' '+a).ids==ids+[v]for a,v in zip(r['answers'],answers))
            j=len(ids)-11-r['frame']
            assert tok.decode(ids[j:j+2]).strip()==r['scene']
            assert tok.decode(ids[-6:-5]).strip()==r['word']
            data.append(dict(ids=ids,scene=j,target=answers))
        assert len({len(r['ids'])for r in data})==1
        D=describe(k)['blocks']
        doc=dict(model=describe(k),rows=data,cols=[[c]for c in sorted(cols)],arms=A,layers=[D-7,D-3])
        write(R/(k+'.json'),doc);print(k,len(cols),data[0])
if __name__=='__main__':
    if 'seal'in sys.argv:
        files=[*src.glob('p4758*.py'),*R.glob('*.json'),R/'protocol.md',*[src/f for f in ['p4755_retry.py','p4747_run.py','p4732_run.py','p4667_run.py','p4754_predict.py','p4612_base.py','p4609_stream.py','research_models.py']]]
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:build()
