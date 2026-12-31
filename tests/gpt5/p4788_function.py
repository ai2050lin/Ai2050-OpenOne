"""Descriptive functional map: one native group, three independent timing readouts and full answers."""
from p4788_map import *
def calculate(tag):
    p=R/tag;st=read(p/'stats.json');doc=read(R/f'{tag}.json')
    g=table(data(tag))
    with (atlas/f'{tag}_tokens.csv').open(encoding='utf-8-sig')as h:
        f={(int(y['row']),y['arm']):y for y in csv.DictReader(h) if y['style']=='stem'and y['step']=='1'}
    out=[];by=[];allrows=[]
    for i in test:
        if g[i]['natural']['trigger']!=1:continue
        r=rows[i];a=r['task'];v=r['value']
        raw=f[i,'natural'];n=float(raw['margin'])
        delta={k:n-float(f[i,k]['margin'])for k in ['content','lateEnergy','old']}
        record=dict(row=i,task=tasks[a],name=r['name'],reference=v,aligned=valid(g,i),natural=raw['out'],
            naturalReference=int(raw['outId'])==doc['labels'][v],baseMargin=n,leadingUnit=int(raw['unit']),
            candidateDrop=delta['content'],controlDrop=delta['lateEnergy'],oldDrop=delta['old'],
            outputAfter=f[i,'content']['out'],answer=g[i]['content']['text'].strip())
        allrows.append(record)
    def measures(seq):
        if not seq:return dict(n=0)
        z=np.array([[u[k]for k in ['baseMargin','candidateDrop','controlDrop','oldDrop']]for u in seq])
        return dict(n=len(seq),startsExact=sum(x['naturalReference']for x in seq),mean=z.mean(0).tolist(),
            median=np.median(z,axis=0).tolist(),moreThanControl=int((z[:,1]>z[:,2]).sum()),candidateFlips=int(((z[:,0]>0)&(z[:,0]-z[:,1]<0)).sum()),
            peakUnits=collections.Counter(x['leadingUnit'] for x in seq).most_common(3))
    for a in range(3):
        sub=[u for u in allrows if u['task']==tasks[a]]
        for val in sorted({r['value']for r in rows if r['task']==a}):
            ix=[u for u in sub if u['reference']==val]
            by.append(dict(attr=a,value=val,visible=measures(ix),aligned=measures([u for u in ix if u['aligned']])))
        out.append(dict(attr=a,visible=measures(sub),aligned=measures([u for u in sub if u['aligned']])))
    save(atlas/f'{tag}_function.csv',allrows)
    write(atlas/f'{tag}_function.json',dict(summary=out,byValue=by))
    for y in out:
        for k in ['visible','aligned']:
            z=y[k];print(tag,y['attr'],k,z['n'],[round(n,3)for n in z.get('mean',[])],z.get('moreThanControl'),z.get('peakUnits',[])[:1])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:calculate(tag)
