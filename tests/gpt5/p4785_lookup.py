"""Print real prompts, candidate logits, top token and continuous activations."""
from p4785_stats import *
def lookup(i):
    t=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    with (R/'case_results.jsonl').open(encoding='utf8')as f:r=json.loads(next(s for j,s in enumerate(f)if i==j))
    print(i,r['pos'],r['answer'],r['other'],r['text'],sep='\n')
    print('target',r['targetZ'][0],{k:round(v[0],5)for k,v in r['pred'].items()if k!='fold'})
    c=r['causal']
    if c is None:
        print(repr(t.decode(r['top'][:1])),np.array(r['option'])[[idx[i],idx[i]^1]]);return
    print('arm, top token, target logit, rival logit, margin, applied z10857')
    for j,arm in enumerate(read(C/'arms.json')[c['kind']]):
        x,y=np.array(c['option'][j])[[idx[i],idx[i]^1]]
        print(arm,repr(t.decode(c['top'][j][:1])),*(round(z,6)for z in [x,y,x-y]),round(c['applied'][j][0],6)if 'applied'in c else '-')
if __name__=='__main__':
    for arg in sys.argv[1:]:lookup(int(arg))
