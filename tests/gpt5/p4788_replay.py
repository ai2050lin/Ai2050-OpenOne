"""Compare all 13 last-position decisions, verify native context replay against free generation."""
from p4788_map import *
B=R/'bridge'
conditions=['raw','new','sameNorm','old','shared','novel','peak','other63','sharedNorm','peakNorm','couch','bench','poppy']
def replay(tag):
    p=B/tag;doc=read(B/(tag+'.json'));cases=read(B/'cases.json')
    for f,h in read(B/'lock.json').items():assert sha(ROOT/f)==h
    for f,h in read(p/'done.json').items():assert sha(p/f)==h
    assert read(p/'run.json')['lock']==sha(B/'lock.json')
    tk=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    g=table(data(tag));u=np.load(p/'native.npz');r=np.load(p/'end.npz')
    scores=r['scores'];top=r['top'];ids=r['ids'];dose=u['dose']
    assert scores.shape==(13,160,4)
    gap=max(float((abs(dose[k]-dose[j])/(1+dose[j])).max())for k,j in [(2,1),(8,4),(9,6)])
    assert gap<1e-4 and np.isfinite(scores).all()and np.all(scores.max(-1)-top[:,:,0]<.003)
    lines=[];err=[];mismatch=[];tableReplay=[];qa=[];
    for j,c in enumerate(cases):
        assert tk.encode(c['prompt']).ids==doc['seq'][j]
        i=c['i'];v=rows[i]['value']
        if doc['match'][j]:
            x=g[i]['donor' if not c['f']else 'natural']
            if len(x['tokens'])>=2:
                good=bool(ids[0,j,0]==x['tokens'][1])
                de=max(abs(float(top[0,j,0])-x['logit'][1]),abs(float(top[0,j,1])-x['rival'][1][1]))
                if not good or de>=.01:mismatch.append([j,de])
                err.append(de)
                if i==273:
                    tableReplay.append([j,de,good])
                    assert good and de<.01
        for k,name in enumerate(conditions):
            a,b,c1,d1=map(float,scores[k,j])
            lines.append(dict(model=tag,row=i,object=rows[i]['name'],value=v,form=c['f'],prompt=c['prompt'],arm=name,
                top=tk.decode([int(ids[k,j,0])]),runner=tk.decode([int(ids[k,j,1])]),winnerLogit=top[k,j,0],runnerLogit=top[k,j,1],dose=dose[k,j],
                furniture=a,data=b,flower=c1,plant=d1,FminusD=a-b,flowerMinusPlant=c1-d1))
    save(atlas/f'{tag}_replay.csv',lines)
    for v in ['furniture','flower']:
        for form in [[0,1],[2,3]]:
            select=[j for j,c in enumerate(cases) if rows[c['i']]['value']==v and c['f']in form]
            value=doc['read'][v];mask=ids[0,select,0]==value
            ix=0 if v=='furniture'else 2
            delta=scores[:,select,ix]-scores[:,select,ix+1]
            qa.append(dict(attr=v,forms=form,n=len(select),raw=int(mask.sum()),conditions={a:dict(shift=float((delta[k]-delta[0]).mean()),
                lost=int((mask&(ids[k,select,0]!=value)).sum()),changed=int((ids[k,select,0]!=ids[0,select,0]).sum()))for k,a in enumerate(conditions)}))
    res=dict(peak=doc['peak'],shared=doc['groups'][4],raw=sha(p/'done.json'),checks=dict(matched=len(err),max=max(err),mismatch=mismatch,table=tableReplay,amplitude=gap),summary=qa)
    write(p/'summary.json',res)
    print(tag,res['peak'],len(res['shared']),str(res['checks'])[:280])
    for h in range(4):
        line=[y for y in lines if y['row']==273 and y['form']==h]
        print(h,' '.join(y['top'].strip()+('%.3f'%y['FminusD'])for y in line))
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:replay(tag)
