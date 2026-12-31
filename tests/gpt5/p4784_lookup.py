"""Fetch one original prompt with raw candidate logits and top tokens."""
from p4784_audit import *
def lookup(i):
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    with (R/'case_results.jsonl').open(encoding='utf8')as f:v=json.loads(next(line for j,line in enumerate(f)if j==i))
    print(i,v['pos'],repr(v['answer']),repr(v['other']),v['text'],sep='\n')
    print('arm top target rival margin Gate Up product')
    y=v['causalResult']
    if y is None:
        u=v['baseline'];a,b=np.array(u['option'])[[idx[i],idx[i]^1]]
        print('base',repr(tk.decode([u['ids'][0]])),a,b,a-b);return
    for j,k in enumerate(y['arms']):
        if policy[i]==0 and k in ['swap24','swap27','swapPair','samePair','lockRule','rule8']:continue
        a,b=np.array(y['options'][j])[[idx[i],idx[i]^1]]
        print(k,repr(tk.decode([y['top'][j][0]])),*('%.6f'%q for q in [a,b,a-b,y['gate'][j],y['up'][j],y['product'][j]]))
if __name__=='__main__':
    for x in sys.argv[1:]:lookup(int(x))
