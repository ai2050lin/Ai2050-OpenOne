"""Inspect a real prompt and the full-vocabulary result at a chosen arm."""
from p4775_stats import *
def lookup(i,op='clean'):
    assert 0<=i<len(rows)
    L=read(M/'lock.json');k=L['arms'].index(op)
    start=i//384*384;b=i%384
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    with np.load(M/f'part{start}.npz')as p:
        assert start>=first or k==0
        def get(key):return p[key][b,k] if start>=first else p['orig_'+key][b]
        result=dict(**rows[i],arm=op,position=len(d['seq'][i])-1,
            top=[[int(j),tk.decode([int(j)]),float(y)]for j,y in zip(get('ids'),get('logits'))],
            options=dict(zip(words,get('option').tolist())))
        if start>=first:result['B31']={str(u):{x:float(p[x][k,b,index])for x in ['gate','up','z']} for index,u in enumerate(anchor)}
        result['cleanMass']={l:p[l+'mass'][b,h].tolist()for l,(h,c)in L['heads'].items()}
        return result
if __name__=='__main__':print(json.dumps(lookup(int(sys.argv[1]),*sys.argv[2:]),indent=2,ensure_ascii=False))
