"""Export human-readable references plus row-level scores and indices into the recorded tensors."""
from p4733_score import *
def export(tag):
    d=R/tag
    S=np.load(d/'scores.npz');L=S['logits'].astype(float)
    T=S['tokens'][:,:,0]
    rows=read(R/f'{tag}.json')['rows']
    a=read(d/'arms.json')
    y=L.argmax(-1);f=sq(center(L-L[0]))
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    with (R/f'{tag}_cases.jsonl').open('w',encoding='utf8')as h:
        for j,row in enumerate(rows):
            fields=dict(phase=4733,run=tag,row=j,request=row['text'],gold=vocab[row['gold']],split=row['split'],name=row['name'],alias=row['alias'],side=row['side'],part=row['part'],name_tokens=row['N'],role_tokens=row['R'],last=len(row['ids'])-1,first=tok.decode([int(T[0,j])]),scores=f'{tag}/scores.npz[:,{j}]',case={})
            for i,k in enumerate(a):
                fields['case'][k]=[int(T[i,j]),vocab[y[i,j]],bool(y[i,j]==row['gold']),float(f[i,j]),float(S['kl'][i,j])]
            print(json.dumps(fields,ensure_ascii=False,separators=(',',':')),file=h)
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:export(t)
