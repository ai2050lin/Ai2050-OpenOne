"""Example: python tests/gpt5/p4772_lookup.py 640 clean"""
from p4772_panel import *
M=R/'main'
def lookup(row,arm='clean',stage='main'):
    if stage=='main':
        doc=read(R/'llama.json');r=read(R/'rows.json')[row]
    else:
        doc=read(R/(stage+'_input.json'));r=doc['rows'][row]
    lock=read(M/'lock.json');j=lock['arms'].index(arm)
    p=np.load(R/stage/f'part{row//640*640}.npz');i=row%640
    if 'ids'not in p:assert j==0
    def item(k):return p[k][i,j]if 'ids'in p else p['natural_'+k][i]
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    label=lambda t:tk.decode([int(t)],skip_special_tokens=False)
    cols=[p['units'].tolist().index(n)for n in lock['units']]
    vals=item('option');h=doc['seq'][row]
    return dict(row=row,stage=stage,arm=arm,prompt=r['text'],answer=r['answer'],last=len(h)-1,
        focus=[(k,label(t))for k,t in enumerate(h)if doc['reg'][row][k]==4],
        top=[(int(t),label(t),float(v))for t,v in zip(item('ids'),item('logits'))],
        options=dict(zip(voc,vals.tolist())),rms=float(item('rms')),margin=float(vals[voc.index(r['left'])]-vals[voc.index(r['right'])]),
        units=lock['units'],naturalZ=p['z'][i,cols].tolist(),naturalGate=p['gate'][i].tolist(),naturalUp=p['up'][i].tolist())
if __name__=='__main__':print(json.dumps(lookup(int(sys.argv[1]),*sys.argv[2:]),ensure_ascii=False,indent=2))
