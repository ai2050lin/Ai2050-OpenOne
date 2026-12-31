"""Post hoc timing audit. Do not relabel the frozen endpoints."""
from p4788_map import *
for tag in MODELS:
    p=R/tag;g=table(data(tag))
    seq=read(p/'stats.json')['all']['matched']
    out=[];stats={}
    for k in ['open','content','both','lateEnergy','energy','old','self','same','second','other']:
        group=[]
        for i in seq:
            x,y=g[i]['natural'],g[i][k]
            assert x['onset']==x['trigger']==1
            if x['text'].strip()==y['text'].strip(): continue
            j=next((n for n,(a,b)in enumerate(zip(x['tokens'],y['tokens'])) if a!=b),min(len(x['tokens']),len(y['tokens'])))
            group.append(dict(row=i,object=rows[i]['name'],task=tasks[rows[i]['task']],arm=k,firstChanged=j,
            trigger=y['trigger'],afterOnset=y['onset'],label=y['label'],prompt=x['prompt'],before=x['text'].strip(),after=y['text'].strip()))
        stats[k]=dict(changes=len(group),first=count(z['firstChanged']for z in group),
            atValue=sum(z['firstChanged']==1 for z in group),delayed=[z['row']for z in group if z['afterOnset']and z['afterOnset']>1])
        out.extend(group)
    save(atlas/(tag+'_timing.csv'),out)
    write(p/'timing.json',stats)
    print(tag,list(stats.items())[:4])
