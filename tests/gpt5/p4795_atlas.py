"""Reconstruct the eligibility funnel without reassigning any held-out object."""
from p4795_lock import *
from p4793_stats import save,paired
import json,csv
def natural():
    atlas.mkdir(exist_ok=True,parents=True)
    doc=read(R/'test.json');b=verified('base');h=choose(b);assert h==doc['route']
    save(atlas/'heads.csv',h['scores'])
    marks={x['seq']:x['scope']for x in doc['cases']}
    sets=collections.defaultdict(list)
    for x in b:
        if x['task']=='color':sets[x['entity']].append(x)
    tab=[];unit=[]
    for w,u in sets.items():
        start=u[0]
        vs=collections.Counter(x['colors'][0]for x in u if x['at']>=0)
        label,n=vs.most_common(1)[0] if vs else ('-',0)
        scope=next((marks[x['seq']]for x in u if x['seq']in marks),'')
        why='few' if n<2 else 'outside8' if label not in groups else 'label'if label!=start['label']else 'discovery' if start['discovery']else 'echo'if start['echo']or start['name']in ('redcurrant','wild strawberry')else 'eligible'
        tab.append(dict(entity=w,name=start['name'],kind=start['kind'],slot=start['slot'],work=start['label'],winner=label,n=n,reason=why,scope=scope,legacy4692=start['old4692'],legacy4792=start['old4792'],
            **{'text'+str(r['form']):r['text']for r in u}))
    save(atlas/'qualification.csv',tab)
    for key,c in groups.items():
        for r in ['units','ctrl']:
            for j,num in enumerate(c[r]):unit.append(dict(block=36,quantity=key,role=r,rank=j+1,unit=num,fit=c['fit'],old='P4792'))
    save(atlas/'units.csv',unit)
    save(atlas/'natural.csv',[{k:y[k]for k in ['seq','prompt','name','entity','form','task','kind','slot','label','text','colors','at','discovery','echo','stop']}for y in b])
    info={}
    for k in ['fruit','other','parts']:
        v=[x for x in tab if (x['kind'] if x['slot']=='whole'else 'parts')==k]
        info[k]=dict(n=len(v),stable=sum(x['n']>=2 for x in v),reasons=collections.Counter(x['reason']for x in v),tested=sum(x['scope']==k for x in v))
    print(info)
    a=np.load(R/'base/trace.npz');summary=[]
    for k in ['fruit','other']:
        for attr in ['color','kind']:
            ix=[x['seq']for x in b if x['slot']=='whole' and x['kind']==k and not x['discovery']and x['task']==attr]
            for j in range(14,36):
                y=a['head'+str(j)][:,ix]
                for i in range(32):
                    summary.append(dict(kind=k,task=attr,block=j,head=i,n=len(ix),meanMass=y[0,:,i].mean(),meanWrite=y[1,:,i].mean()))
    save(atlas/'field.csv',summary)
    write(R/'funnel.json',info)
if __name__=='__main__':natural()
