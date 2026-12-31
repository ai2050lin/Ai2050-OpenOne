"""Read an actual token, prompt, branch and raw scores, no model run."""
from p4773_stats import *
def lookup(n,arm='clean',stage='main'):
    main=stage=='main'
    doc0=doc if main else read(R/(stage+'_input.json'))
    row=(rows if main else doc0['rows'])[n]
    start=0 if not main or n<448 else 448+512*((n-448)//512)
    with np.load(R/stage/f'part{start}.npz')as p:
        i=n-start;k=j(arm);assert 'ids'in p or k==0
        def get(s):return p[s][i,k]if 'ids'in p else p['natural_'+s][i]
        tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
        h=k if k<14 else 6 if k>=j('nine')else 0
        z0=p['gate'][h,i] if 'ids'in p else p['gate'][0,i]
        v=get('option')
        return dict(row=n,stage=stage,task=row,position=len(doc0['seq'][n])-1,branch=arm,gate=z0.tolist(),up=p['up'][h,i].tolist(),
            winners=[[int(a),tk.decode([int(a)]),float(b)] for a,b in zip(get('ids'),get('logits'))],
            options={u:float(v[voc.index(u)])for u in ['country',row['right']]},margin=float(v[0]-v[voc.index(row['right'])]))
if __name__=='__main__':print(json.dumps(lookup(int(sys.argv[1]),*sys.argv[2:]),ensure_ascii=False))
