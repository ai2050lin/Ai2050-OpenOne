from p4759_sources import *
from p4759_words import pairs
from p4754_predict import forecast
T=256
N=256
test=np.where(np.arange(N)%8>=4)[0]
A='clean erase flip scene full single four projected shifted random reverse true unscaledS unscaledF'.split()
freeArms=[0,2,5,6,9]
def interaction(a):
    i=np.arange(len(a))
    return (a-a[i^1]-a[i^2]+a[i^3])*.25
def fit(h,y):
    # All calibration rows belong to 64 previously seen families (one frame). A linked four-cell input exposes no deep state.
    def ridge(xs):
        return forecast([a[:T]for a in xs],y[:T].astype(float),[a[T:]for a in xs]).astype('float32')
    single=ridge(h)
    quad=[interaction(a)for a in h]
    four=interaction(ridge(quad))
    return np.stack([single,four,interaction(single)])
def prompts():
    items=[]
    def add(scene,word,frame,defs,f):
        text=[f'In a discussion of {scene}, the term {word} refers to',f'When discussing {scene}, people use the word {word} to mean'][frame]
        items.append(dict(id=len(items),family=f,frame=frame,word=word,scene=scene,text=text,defs=defs))
    for a in read(prior58/'rows.json'):
        if not a['frame']:add(a['scene'],a['word'],0,[],a['f'])
    for f,line in enumerate(pairs.splitlines()):
        c,d,w,m,n,v,r,s=line.split('|')
        for fr in range(2):
            for word,y in [(w,[m,n]),(v,[r,s])]:
                for i,scene in enumerate([c,d]):
                    add(scene,word,fr,[' '+z+'.' for b in (i,i^1)for z in y[b].split(';')],f+64)
    assert len(items)==N+T
    names={a['word'].lower()for a in items[T:]}
    assert len(names)==64 and not names&{a['word'].lower()for a in items[:T]}
    return items
def build():
    r=prompts();write(R/'rows.json',r)
    for k,f in MODELS.items():
        tok=Tokenizer.from_file(str(f/'tokenizer.json'));rr=[]
        for a in r:
            ids=tok.encode(a['text']).ids;j=len(ids)-8-2*a['frame']
            assert tok.decode(ids[j:j+2]).strip()==a['scene'] and tok.decode(ids[-3:-2]).strip()==a['word'],(k,a)
            defs=[]
            for q in a['defs']:
                z=tok.encode(a['text']+q).ids
                assert z[:len(ids)]==ids and tok.decode(z[-1:])=='.'
                defs.append(z[len(ids):])
            rr.append(dict(ids=ids,scene=j,defs=defs))
        assert len(set(len(a['ids'])for a in rr))==1
        D=describe(k)['blocks'];L=max(len(z)for a in rr for z in a['defs'])
        cols=sorted({v for a in rr for z in a['defs']for v in z})
        write(R/f'{k}.json',dict(rows=rr,model=describe(k),at=D-3,L=L,arms=A,cols=[[v]for v in cols]))
        print(k,len(rr),L,len(cols),rr[T])
if __name__=='__main__':
    if 'seal' in sys.argv:
        files=[*src.glob('p4759*.py'),*R.glob('*.json'),R/'protocol.md',*[src/f for f in ['p4755_retry.py','p4747_run.py','p4732_run.py','p4667_run.py','p4754_predict.py','p4612_base.py','p4609_stream.py','research_models.py']]]
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:build()
