"""Deduplicate within each item only. Arm/model identities stored separately."""
from p4761_panel import *
import re
def fragments(k):
    end=read(MODELS[k]/'config.json')['eos_token_id']
    eos=set(end if isinstance(end,list)else [end])
    tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    f=read(R/k/'free.json');assert f['steps']==8
    def clip(ids):
        assert len(ids)==8
        t=ids[:next((i for i,x in enumerate(ids)if x in eos),8)]
        return re.split(r'(?<=[.!?。！？])|\n',tk.decode(t,skip_special_tokens=False),maxsplit=1)[0].strip()
    z=[[] for _ in range(N)];it=iter(f['tokens'])
    for a,ii in free:
        for i in ii:z[i].append(clip(next(it)))
    assert next(it,None)is None
    return z
def prepare():
    m={k:fragments(k)for k in MODELS}
    rng=np.random.default_rng(4761);panel=rows()
    tasks=[];key={}
    for j,i in enumerate(rng.permutation(N).tolist()):
        pool=sorted({s for v in m.values()for s in v[i]});rng.shuffle(pool)
        r=panel[i]
        tasks.append(dict(j=j,scene=r['scene'],word=r['word'],candidates=pool))
        key[j]=dict(idx=i,arms={k:[pool.index(s)for s in v[i]]for k,v in m.items()})
    write(R/'snippets.json',tasks);write(R/'lookup.json',key)
if __name__=='__main__':
    if 'prepare'in sys.argv:prepare()
    else:
        for a in read(R/'snippets.json')[int(sys.argv[1]):int(sys.argv[2])]:
            print(a['j'],a['word'],a['scene'],' || '.join(a['candidates']))
