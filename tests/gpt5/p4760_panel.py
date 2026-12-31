from p4760_sources import *
from p4760_words import data
A='clean swap block joint cleanKV swapKV crossRescue wrongRescue wrongWord random last replay'.split()
N=len(data.splitlines())*4
test=np.where(np.arange(N)%4>=2)[0]
# Free panel has all intact A/B, B in the other four arms.
free=[(0,np.arange(N)),*[(j,test)for j in (1,2,3,4)]]
def rows():
    out=[]
    old={r['word'].lower()for r in read(prior59/'rows.json')}
    for i,line in enumerate(data.splitlines()):
        w,a,b,c,d,s,u=line.split('|')
        assert w not in old and not set((a+' '+b).lower().split())&set((c+' '+d).lower().split()),line
        for j,topic in enumerate((a,b,c,d)):
            phrase=lambda word:f'In {topic}, the word {word} means'
            out.append(dict(i=len(out),f=i,word=w,scene=topic,frame=j//2,sense=j%2,text=phrase(w),control=phrase('work'),defs=[' '+v+'.'for v in ([s,u]if j%2==0 else [u,s])]))
    assert len({r['word']for r in out})==N//4
    return out
def build():
    rr=rows();write(R/'rows.json',rr)
    for k,f in MODELS.items():
        tok=Tokenizer.from_file(str(f/'tokenizer.json'));tr=[]
        for r in rr:
            ids,cc=(tok.encode(r[n]).ids for n in ('text','control'))
            assert len(ids)==len(cc) and tok.decode(ids[-2:-1]).strip()==r['word'] and tok.decode(ids[-7:-5]).strip()==r['scene'],(k,r,ids,tok.decode(ids[-7:-5]))
            assert ids[:-2]==cc[:-2]and ids[-1]==cc[-1]
            defs=[]
            for q in r['defs']:
                z=tok.encode(r['text']+q).ids
                assert z[:len(ids)]==ids and tok.decode(z[-1:])=='.'
                defs.append(z[len(ids):])
            tr.append(dict(ids=ids,cc=cc,defs=defs))
        assert len({len(a['ids'])for a in tr})==1
        for i,a in enumerate(tr):
            assert not set(a['ids'][-7:-5])&set(tr[i^2]['ids'][-7:-5])
        L=max(len(z)for a in tr for z in a['defs'])
        write(R/f'{k}.json',dict(rows=tr,model=describe(k),L=L,arms=A,cols=[[tr[0]['ids'][-1]]]))
        print(k,N,len(tr[0]['ids']),tr[0],L)
if __name__=='__main__':
    if 'seal'in sys.argv:
        files=[*src.glob('p4760*.py'),*R.glob('*.json'),R/'protocol.md',*[src/f for f in ['p4759_run.py','p4759_panel.py','p4755_retry.py','p4747_run.py','p4732_run.py','p4667_run.py','p4612_base.py','p4609_stream.py','research_models.py']]]
        assert not (R/'seal.json').exists()and(R/'verified.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:build()
