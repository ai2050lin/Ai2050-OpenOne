"""Exploratory audit of top-1 topic spelling. Frozen primary gate remains untouched."""
from p4781_stats import *
from collections import Counter
def main():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    with (R/'case_results.jsonl').open(encoding='utf8')as f:
        x=[json.loads(line)for line in f]
    out={};detail=[]
    for st in styles:
        i=a[(style==st)&np.array([q['valid']for q in x])]
        y=np.array([[tk.decode([t[0]])for t in v['top3']]for v in x])
        folded=np.array([[u.strip().casefold()==q['answer'].casefold() for u in yy]for q,yy in zip(x,y)])
        exact=np.array([q['correct']for q in x])
        out[st]={}
        for label,sub in [('all',i),('letter',i[mode[i]==0]),('role',i[mode[i]==1])]:
            q=sub[sub%2==0]
            def both(k):
                return [int((folded[v,k]&folded[v^1,k]).sum())for r in (0,1)for v in [q[np.array([x[z]['H']==r for z in q])]]]
            out[st][label]=dict(n=len(sub),spelling=dict(Counter(y[sub,0].tolist())),strict=int(exact[sub,0].sum()),
                variants={k:dict(ok=int(folded[sub,j(k)].sum()),both=both(j(k)))for k in arms})
        for z in i:detail.append(dict(row=z,style=st,mode=mode[z],expected=x[z]['answer'],actual=y[z,0],folded=folded[z,0],
             off=y[z,j('off')],lockboth=y[z,j('lockboth')],fix=y[z,j('fix')],returned=exact[z,0]and not exact[z,j('off')]and exact[z,j('fix')]))
    table('spelling.csv',detail)
    write(R/'spelling.json',out)
    for k,g in out['direct'].items():print(k,g['spelling'],{z:g['variants'][z]for z in ['clean','off','wrong','fix','rotOff']})
    print('bare',out['bare']['all']['variants']['clean'])
if __name__=='__main__':main()
