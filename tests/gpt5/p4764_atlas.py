"""Preserve native IDs, per-unit context response and exact matched row links without re-clustering."""
from p4764_score import *
labels={'object0':'同色问物','label0':'同色问标签','object1':'冲突问物','label1':'冲突问标签','plain':'无标签','implicit0':'标签不同于原首选','implicit1':'标签等于原首选','Copy0':'抄写 · word','Define0':'定义 · word','Copy1':'抄写 · answer','Define1':'定义 · answer','Copy2':'抄写 · Response','Define2':'定义 · Response','Text':'Text','Note':'Note'}
def publish(k,supplement=False):
    from p4764_extension_score import make
    import p4764_qualified as qualified, p4764_extra as extra
    folder=R/supplement if supplement else R
    t=make(qualified if supplement=="qualified"else extra) if supplement else Run(k);q=t.q;rep=read(folder/f'{k}_report.json');d=t.d;p=primary[k]
    source=base/'p4763'/f'{k}.json';prior=read(source)
    gid=prior['parent']['group']
    nodes={};groups={};links=[]
    def add(label,members,arm):
        groups[label]=dict(ids=members,arm=arm)
        for key in members:nodes.setdefault(key,dict(memberOf=[]))['memberOf'].append(label)
    def connect(label,target,metric,mode='mean'):
        links.append(dict(source=label,target=target,measure=metric,aggregation=mode,
          primary=rep['pairs'][p].get(mode,{}).get(metric),contexts={a:b['ci'][metric]for a,b in rep['full'].items()if b['n']and metric in b['ci']}))
    add(gid,t.names,'off');connect(gid,'firstToken','off')
    if q:
        for j,key in enumerate(t.names):connect(key,'firstToken','u'+str(j),'first')
        for a in ['head','mlps','joint']:
            name='P4763.'+a;oldg=prior['groups'][name]
            arm={'head':'heads','mlps':'mlps','joint':'both'}[a]
            add(name,oldg['ids'],arm);connect(name,'firstToken',arm,'first')
            connect(name,gid,{'head':'headRescue','mlps':'mlpRescue','joint':'upGain'}[a],'first')
    else:
        for a in ['early','late']:
            label='P4763.'+a;add(label,prior['groups'][label]['ids'],a);connect(label,'firstToken',a)
    for a,ms in t.doc['target'].items():
        for j,u in enumerate(ms):
            key=f'B{a}/U{u}'
            nodes[key].update(column=j,structural=prior['nodes'][key]['structural'],
              heldContexts={c:r['units'][key]for c,r in rep['full'].items()if r['n']})
    summary={}
    for a,r in rep['pairs'].items():
        summary[a]={key:r[key]for key in ('n','eligible','avgGap','maxGap','signedGap','blocks')if key in r}
        if not r['n']:continue
        for side in ('first','second','mean','difference'):
            vals=r[side]['ci'] if side in ('first','second')else r[side]
            summary[a][side]={m:vals[m]for m in ['effect','upGain','upVsGate','entropy','accGain','refGain','literalCtrl']if m in vals}
    v={z:r for z,r in rep.items()if type(r)==bool}
    v['eligible']=rep['pairs'][p]['eligible']
    obj=dict(schema='native-1.2',model=k,run=f'P4764/{k}/'+sha(d/'plan.json')[:16],snapshot=prior['snapshot'],
       scope='prompt.last / generation 0 / native down_proj input / zero-based',arms=t.A,
       parent=dict(release='p4763',sha=sha(source),group=gid),primary=p,verdict=v,nodes=nodes,groups=groups,links=links,
       pairs={a:v.tolist()for a,v in t.validPairs.items()},summary=summary,legend=['topID','token','originalLogP','referenceLogP','literalLogP','entropy','KL'],
       evidence=dict(root=folder.relative_to(ROOT).as_posix(),freeze=sha(d/'freeze.json'),score=sha(d/'scores.npz'),report=sha(folder/f'{k}_report.json')))
    if supplement:
        obj['run']=obj['run'].replace('P4764/', 'P4764/'+supplement+'/')
        return t,rep,obj
    if q:
        for name in ['extension','qualified']:obj[name]=publish(k,name)[2]
    release.mkdir(exist_ok=True);file=release/f'{k}.json'
    if file.exists():assert read(file)==obj
    else:write(file,obj)
    return t,rep,obj
