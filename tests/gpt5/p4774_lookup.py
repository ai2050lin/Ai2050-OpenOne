"""Inspect any zero-based row and branch. Supply 'select' as the third argument for paired prompts."""
from p4774_stats import *
def lookup(i,k='clean',stage='main'):
    main=stage=='main'
    r=rows[i]if main else read(R/'select_input.json')['rows'][i]
    start=i if main else i+256
    b=0 if start<256 else 256+(start-256)//384*384
    h=start-b;F=read(M/'lock.json');arm=F['arms'].index(k)
    p=np.load(R/stage/f'part{b}.npz')
    assert b or arm==0
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    def get(name):return p[name][h,arm] if b else p['orig_'+name][h]
    idx=[units.index(v)for v in anchor]
    v=dict(row=i,stage=stage,arm=k,prompt=r['text'],target=r['answer'],
        last=len((seq if main else read(R/'select_input.json')['seq'])[i])-1,units=anchor,
        natural=p['naturalZ'][h,idx].tolist(),top=[[int(x),tk.decode([int(x)]),float(y)]for x,y in zip(get('ids'),get('logits'))],
        options=dict(zip(words,get('option').tolist())),rms=float(get('rms')))
    if b:
        base=k.split('_')[0];u=F['arms'].index(base) if base in F['arms'][:11]else 0
        v.update(beforeLocalEdit={a:p[a][u,h,idx].tolist()for a in ['gate','up','z']})
    return v
if __name__=='__main__':print(json.dumps(lookup(int(sys.argv[1]),*sys.argv[2:]),indent=2,ensure_ascii=False))
