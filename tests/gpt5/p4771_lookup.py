"""Read one frozen prompt and its branch. python tests/gpt5/p4771_lookup.py 514 choiceUp"""
from p4771_panel import *
M=R/'main'
def lookup(i,arm='clean'):
    assert 0<=i<2560
    rows=read(R/'rows.json');doc=read(R/'llama.json')
    p=np.load(M/f'part{i//512*512}.npz');k=i%512
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    if i<512:assert arm=='clean'
    j=read(M/'lock.json')['arms'].index(arm)
    def item(name):return p[name][k,j]if i>=512 else p['natural_'+name][k]
    def label(t):return tk.decode([int(t)],skip_special_tokens=False)
    row=rows[i]
    return dict(row=i,arm=arm,prompt=row['text'],answer=row['answer'],last=len(doc['seq'][i])-1,source=[row['source'],label(row['token'])],units=G8,gate=p['gate'][k].tolist(),up=p['up'][k].tolist(),
        z=p['z'][k,[p['units'].tolist().index(u)for u in G8]].tolist(),
        branchGate=p['branchGate'][:,k].tolist()if i>=512 else None,branchUp=p['branchUp'][:,k].tolist()if i>=512 else None,
        top=[(int(h),label(h),float(v))for h,v in zip(item('ids'),item('logits'))],
        options=dict(zip(voc,item('option').tolist())),rms=float(item('rms')))
if __name__=='__main__':print(json.dumps(lookup(int(sys.argv[1]),*sys.argv[2:]),indent=2,ensure_ascii=False))
