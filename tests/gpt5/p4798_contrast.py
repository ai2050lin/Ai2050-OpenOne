from p4798_stats import *
def main(saveout=False):
    data=verified('equal');base=verified('base');st=read(R/'stats.json');tr=np.load(R/'equal/trace.npz')
    old=verified('fixed');control={(x['case'],x['arm']):x for x in old}
    measure=np.load(R/'fixed/trace.npz')['out'][:,0];n={(x['case'],x['arm']):float(m)for x,m in zip(old,measure)}
    g=collections.defaultdict(dict);rows=[]
    for j,x in enumerate(data):
        i=x['case'];a=base[x['seq']];k=x['arm'];vs,_,state=parse(x['text'],x['stop'])
        if k=='natural':assert x['tokens']==a['tokens'] and x['stop']==a['stop']
        v=dict(row=j,case=i,seq=x['seq'],name=a['name'],part=a['slot'],form=a['form'],prompt=a['prompt'],arm=k,
            color=a['label'],held=state=='single'and vs==[a['label']],answer=x['text'],stop=x['stop'],margin=x['margin'],magnitude=float(tr['out'][j]),
            original=control[i,'natural']['margin'],delta=x['margin']-control[i,'natural']['margin'],initial=n.get((i,k)))
        g[i][k]=v;rows.append(v)
    z={}
    for group in ('primary','fresh','distinct','same'):
        for k in 'CL':
            side=[k+'15',k+'6']
            for limited in [False,True]:
                ps=[a for a in st['groups'][group]if not limited or min(g[a*2+p][k+'15']['magnitude']for p in [0,1])>=.01]
                if not ps:continue
                ids=[a*2+p for a in ps for p in [0,1]]
                change=np.array([[abs(g[i][u]['delta'])for u in side]for i in ids]).reshape(-1,2,2).mean(axis=1)
                val=np.array([[g[i][u]['magnitude']for u in side]for i in ids])
                assert np.max(abs(val[:,0]-val[:,1]))<.0001
                assert all(abs(g[i][side[0]]['magnitude']-min(n[i,u]for u in side))<.001 for i in ids)
                z[group+k+('Stable'if limited else '')]=dict(n=len(ps),wins=int(sum(change[:,0]>change[:,1])),mad=change.mean(0).tolist(),
                    orig=[float(np.mean([n[i,u]for i in ids]))for u in side],equal=val.mean(0).tolist(),held=[sum(g[i][u]['held']for i in ids)for u in side+['both'+k]])
    z['errors']={k:float(tr[k])for k in ('attention','mixErr','equal')}
    if saveout:
        table('matched',rows);write(R/'contrast.json',z)
        lines=(R/'case_results.jsonl').read_text('utf8').splitlines()
        if not any(json.loads(l)['stage']=='equal'for l in lines):
            with (R/'case_results.jsonl').open('a',encoding='utf8')as f:
                for row,x in zip(rows,data):f.write(json.dumps(dict(stage='equal',trace=x,**row),ensure_ascii=False)+'\n')
    return z
if __name__=='__main__':
    for k,v in main(True).items():
        if 'primary'in k or k in ('distinctC','distinctL','errors'):print(k,v)
