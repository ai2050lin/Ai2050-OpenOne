"""Unique snippets without arm, score or model identifiers. Preserve a separate recovery index."""
from p4759_panel import *
import re
def fragments(k):
    d=R/k;doc=read(R/f'{k}.json');f=read(d/'free.json')
    eos=read(MODELS[k]/'config.json')['eos_token_id']
    ends=set(eos if isinstance(eos,list)else [eos])
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    assert f['arms']==freeArms and f['steps']==9
    def clip(tokens):
        span=tokens[:next((i for i,x in enumerate(tokens)if x in ends),len(tokens))]
        txt=tok.decode(span,skip_special_tokens=False)
        return re.split(r'(?<=[.!?。！？])|\n',txt,maxsplit=1)[0].strip()
    return np.array([clip(t)for t in f['tokens']]).reshape(len(freeArms),-1)
def prepare():
    outputs={k:fragments(k)for k in MODELS}
    rng=np.random.default_rng(4759)
    order=rng.permutation(len(test)).tolist()
    tasks=[];key={}
    for j,idx in enumerate(order):
        row=read(R/'rows.json')[T+test[idx]]
        pool=sorted(set(s for labels in outputs.values()for s in labels[:,idx]))
        rng.shuffle(pool)
        tasks.append(dict(j=j,scene=row['scene'],word=row['word'],candidates=pool))
        key[j]={'idx':idx,'map':{k:[pool.index(w)for w in a[:,idx]]for k,a in outputs.items()}}
    write(R/'snippets.json',tasks);write(R/'assignment.json',key)
if __name__=='__main__':
    if 'prepare'in sys.argv:prepare()
    else:
        for row in read(R/'snippets.json')[int(sys.argv[1]):int(sys.argv[2])]:
            print(row['j'],row['word'],row['scene'],' || '.join(row['candidates']))
