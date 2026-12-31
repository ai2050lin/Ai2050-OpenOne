"""Local prompt lookup, e.g. p4776_lookup.py 384 offH."""
from p4776_stats import *
def get(i,op):
    assert 0<=i<len(rows)
    L=read(M/'lock.json');k=L['arms'].index(op);h=i//384*384;b=i%384
    assert h or not k
    tok=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    with np.load(M/f'part{h}.npz')as p:
        val=lambda key:p[key][b,k]if h else p['orig_'+key][b]
        entry=dict(**rows[i],last=len(doc['seq'][i])-1,arm=op,top=[[int(t),tok.decode([int(t)]),float(v)] for t,v in zip(val('ids'),val('logits'))],scores=dict(zip(words,val('option').tolist())))
        if h:
            entry.update(B31={str(uid):[float(p[name][k,b,col])for name in ['gate','up','z']] for col,uid in enumerate(anchor)})
            entry['clean_writers']={q:{str(u):[float(p[q+key][b,c]) for key in ['G','U','M']]for c,u in enumerate(L[q]['M'][0])} for q in map(str,range(14,21))}
    return entry
if __name__=='__main__':print(json.dumps(get(int(sys.argv[1]),sys.argv[2]if len(sys.argv)>2 else 'clean'),ensure_ascii=False,indent=2))
