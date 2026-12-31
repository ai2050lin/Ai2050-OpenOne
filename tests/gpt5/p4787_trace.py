"""Native coordinate map. Geometry is tested on untouched examples, removal measured separately."""
from p4787_stats import *
def cos(x,y):
    x=x-x.mean(0);y=y-y.mean(0)
    return (x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12))@(y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-12)).T
def measure(x,y,ix,grid):
    # Compare first and second form in a common state space.
    c=cos(x.astype(float),y.astype(float))
    labels=np.array([rows[i]['value']for i in ix]);tokens=np.array([grid[i]['natural']['tokens'][0]for i in ix])
    tf=np.array([grid[i]['first']['tokens'][0]for i in ix])
    a=labels[:,None]==labels[None,:];match=tokens[:,None]==tf[None,:]
    same=a&~np.eye(len(ix),dtype=bool)
    dct=dict(n=len(ix),selfCos=float(np.diag(c).mean()) if len(ix)else None)
    def aggregate(k,m):
        x1=same&m;x0=~a&m
        v=(x1.sum(1)>0)&(x0.sum(1)>0)
        u=(x1*c).sum(1)[v]/x1.sum(1)[v]-(x0*c).sum(1)[v]/x0.sum(1)[v]
        dct[k]=dict(n=len(u),rows=np.array(ix)[v].tolist(),delta=float(u.mean())if len(u)else None)
    aggregate('all',np.ones_like(same));aggregate('firstTokenMatch',match)
    return dct
def save(f,arr):
    with f.open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.DictWriter(h,fieldnames=arr[0]);w.writeheader();w.writerows(arr)
def mapone(tag):
    data=output(tag);gr=table(data);p=R/tag
    doc=read(R/f'{tag}.json');b=doc['model']['blocks']-4
    trace=np.load(p/'trace.npz');ids=trace['keep'];where={int(x):i for i,x in enumerate(ids)}
    lock=np.load(p/'lock.npz');stats=read(p/'stats.json')
    units=[];events=[];geo=[];stages={};allcases=[]
    for h in [0,8,14,b]:
        ab=trace['h'+str(h)]
        stages[f'name{h}']=ab[0];stages[f'end{h}']=ab[1]
    # Gather z, Gate and Up before interventions, indexed by natural trajectory.
    z0=trace['z0'];z1=trace['z1'];_,first=trace['index1']
    for a in range(3):
        subset=stats['by'][a]['eligible']
        if not subset:continue
        nn=np.array([gr[i]['natural']['id']for i in subset]);ff=np.array([gr[i]['first']['id']for i in subset])
        q=np.array(subset)*2+1;f=q-1
        record={}
        for k,x in stages.items():
            if k=='end0':continue
            record[k]=measure(x[q],x[f],subset,gr)
        for role in ['groups','ctrl','old']:
            grp=lock[role][a];u=[where[j]for j in grp]
            for step,(z,qq,other)in enumerate(((z0,q,f),(z1,first[nn],first[ff]))):
                sig=z[:,qq][:,:,u];aux=z[:,other][:,:,u]
                mark=f'{role}{step}'
                record[mark]=measure(sig[2],aux[2],subset,gr)
                for rank,j in enumerate(grp):
                    act=sig[2,:,rank];m=int(abs(act).argmax())
                    units.append(dict(model=tag,block=b,task=tasks[a],role=role,rank=rank+1,unit=j,step=step,
                     score=lock['scores'][a,j],downNorm=lock['norm'][j],eligible=len(q),meanGate=sig[0,:,rank].mean(),
                     meanUp=sig[1,:,rank].mean(),meanZ=act.mean(),sdZ=act.std(),strongRow=subset[m],strongValue=act[m]))
        geo.append(dict(task=a,signal=record))
        for i in subset:
            x=gr[i]
            def winner(step):
                u=lock['groups'][a]
                r=z0[:,2*i+1]if not step else z1[:,first[x['natural']['id']]]
                loc=np.argmax(abs(r[2,[where[v]for v in u]])*lock['norm'][u])
                j=int(u[loc]);g,v,y=r[:,where[j]]
                return dict(unit=j,gate=float(g),up=float(v),product=float(y),write=float(abs(y)*lock['norm'][j]))
            e=dict(model=tag,row=i,object=rows[i]['name'],task=tasks[a],reference=rows[i]['value'],raw=x['natural']['text'].strip(),
               remove=x['off']['text'].strip(),control=x['equal']['text'].strip(),repair=x['rephrase']['text'].strip(),
               same=x['same']['text'].strip(),other=x['other']['text'].strip(),old=x['old']['text'].strip(),promptOnly=x['promptOnly']['text'].strip(),offLabel=x['off']['label'])
            for step in [0,1]:
                for k,v in winner(step).items():e[f'{k}{step}']=v
            events.append(e)
    for r in rows:
        if r['split']=='fit':continue
        for arm in ['natural','off']:
            if arm not in gr[r['id']]:continue
            i=gr[r['id']][arm]['id']
            for step in range(len(data[i]['tokens'])):
                if step not in (0,1):continue
                k=2*r['id']+1 if not step else first[i]
                act=(z0 if not step else z1)[2,k]
                grp=lock['groups'][r['task']];w=act[[where[u]for u in grp]]
                allcases.append(dict(row=r['id'],arm=arm,position=step,block=b,group=r['task'],beforeNorm=np.linalg.norm(w),afterNorm=0 if arm=='off'else np.linalg.norm(w),
                      winner=data[i]['tokens'][step],score=data[i]['logit'][step],runner=data[i]['rival'][step][0],margin=data[i]['logit'][step]-data[i]['rival'][step][1]))
    save(atlas/f'{tag}_units.csv',units);save(atlas/f'{tag}_events.csv',events);save(atlas/f'{tag}_token.csv',allcases)
    write(atlas/f'{tag}.json',dict(model=tag,run=sha(p/'plan.json'),raw=sha(p/'done.json'),lock=sha(p/'lock.npz'),layer=b,
      groups=lock['groups'].tolist(),old=lock['old'].tolist(),controls=lock['ctrl'].tolist(),geometry=geo))
    print(tag,len(events),[(i['task'],i['signal']['groups0']['all']['delta'],i['signal']['ctrl0']['all']['delta'])for i in geo])
if __name__=='__main__':
    atlas.mkdir(exist_ok=True,parents=True)
    for tag in sys.argv[1:]or MODELS:mapone(tag)
