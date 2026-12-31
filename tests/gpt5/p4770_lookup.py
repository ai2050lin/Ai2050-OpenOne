"""Run: python tests/gpt5/p4770_lookup.py 765 off [main|cross]."""
from p4770_panel import *
def lookup(i,arm='clean',section='main'):
    assert section in ['main','cross']
    main=section=='main'
    name='case_results.jsonl' if main else 'cross_cases.jsonl'
    with (R/name).open(encoding='utf8') as fp:
        row=next(json.loads(line) for j,line in enumerate(fp) if j==i)
    f=np.load(R/row['file']);k=row['index']
    arms=read(R/'main/lock.json')['arms'] if main else read(R/'cross/arms.json')
    if 'ids'not in f:assert arm=='clean'
    def get(key):return f[key][k,arms.index(arm)]if 'ids'in f else f['natural_'+key][k]
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    z=f['z'][k,[f['units'].tolist().index(u) for u in G8]]
    return dict(panel=section,row=i,arm=arm,prompt=row['text'],fixedSuffix=' 1.' if row['form']=='legacy' else '',answer=row['answer'],position=len(row['inputIds'])-1+3*(row['form']=='legacy'),units=G8,
        naturalGate=f['gate'][k].tolist(),naturalUp=f['up'][k].tolist(),naturalZ=z.tolist(),
        outputs=[(int(t),tk.decode([int(t)],skip_special_tokens=False),float(v)) for t,v in zip(get('ids'),get('logits'))],
        logits=dict(zip(read(R/'llama.json')['words'],get('option').tolist())),rms=float(get('rms')))
if __name__=='__main__':print(json.dumps(lookup(int(sys.argv[1]),*sys.argv[2:]),indent=2,ensure_ascii=False))
