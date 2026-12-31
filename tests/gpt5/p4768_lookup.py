"""Look up any original prompt and its native paths (zero-based)."""
from p4768_panel import *
def lookup(row,arm='clean'):
    assert 0<=row<3456
    with (R/'case_results.jsonl').open(encoding='utf8')as fp:
        r=json.loads(next(x for i,x in enumerate(fp)if i==row))
    if 'held'not in r:return r
    i=r['held'];atlas=read(release/'llama.json');j=atlas['arms'].index(arm)
    a=np.load(R/'main/scores.npz');u=a['applied'][i,j]
    tokens=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    q=r.pop('arms')[arm]
    q['pieces']=[tokens.decode([v],skip_special_tokens=False)for v in q['ids']]
    h=a['h14'][i,j]
    q['appliedB31']=([0,0]if arm=='terminalOff'else a['terminal'][i,0 if arm=='terminalBack'else j].tolist())
    q['appliedH14norm']=0 if arm=='head14Off'else float(np.linalg.norm(h))
    return dict(case=r,arm=arm,out=q,units={k:float(u[v['column']])for k,v in atlas['nodes'].items()if 'column'in v},
        cleanAttention=[[tokens.decode([x],skip_special_tokens=False),r['reg'][p],*[float(a[g+'Attention'][i,p])for g in ['object','format']]]for p,x in enumerate(r['ids'])])
if __name__=='__main__':print(json.dumps(lookup(int(sys.argv[1]),*sys.argv[2:]),ensure_ascii=False,indent=1))
