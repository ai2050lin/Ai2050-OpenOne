"""Post-lock summaries of real trajectories and held fixed-history interventions."""
import p4769_stats as st
st.setup()
from p4769_stats import *
def free():
    rec=read(G/'held.json');chk=read(G/'check.json');lookup=collections.defaultdict(dict)
    for r in rec:lookup[r['pos']][r['arm']]=r
    def label(z):
        v=z['ids'];r=rows[z['pos']];s=z['text'].lower();n=v[:3]==[220,16,13]
        ans=re.match(r'^\s*(?:1\.\s*)?([a-z]+)\b',s)
        return dict(space=v[0]==220,one=v[:2]==[220,16],numbered=n,direct=v[0]in r['target'],
           category=bool(ans and ans[1]==r['truth']),numberAndCorrect=bool(n and ans and ans[1]==r['truth']),
           digit=bool(re.match(r'^\s*1(?:\s|$|[.,])',s)),repeat=bool(re.match(r'^\s*give\b',s)))
    result={};parts=collections.defaultdict(list)
    for z in rec:
        k=z['pos'];r=rows[k]
        key=r['mode']+'_'+str(r['active'])+'_'+z['arm']
        a=result.setdefault(key,collections.Counter());a.update(label(z));a['n']+=1
        if z['arm']!='clean':continue
        v=z['ids'];x=np.array(z['local'])
        assert len(x)==len(v) and (x[:,0,0]==v).all()
        def add(name,j):
            parts[name].append((k,j,x[j,0,1]-x[j,1:,1],x[j,1:,0]!=v[j]))
        if r['mode']=='digit':
            if v[:2]==[220,16]:add('digitOne',1)
            continue
        if v[0]==220:add('space',0)
        if v[:2]==[220,16]:add('one',1)
        if v[:3]==[220,16,13]:
            add('dot',2)
            if len(v)>3:
                add('after',3)
                if v[3]in r['target']:add('correctAfter',3)
        if v[0]in r['target']:add('direct',0)
    summary={}
    for k,list0 in parts.items():
        loss=np.stack([p[2]for p in list0]);flip=np.stack([p[3]for p in list0])
        summary[k]=dict(n=len(list0),nobj=len({rows[p[0]]['obj']for p in list0}),meanDrop=loss.mean(0).tolist(),
                       positive=(loss>0).sum(0).tolist(),changed=flip.sum(0).tolist(),rows=[p[0]for p in list0])
    cases=[v for v in lookup.values()if 'via'in v]
    full={a:sum(x[a]['ids']!=x['clean']['ids']for x in cases)for a in ['list','via']}
    full.update(saved=sum(x['list']['ids']!=x['clean']['ids']==x['via']['ids'] for x in cases),
                lost=sum(x['list']['ids']==x['clean']['ids']!=x['via']['ids']for x in cases))
    return lookup,dict(counts=dict(result),local=summary,extra=chk['extra'],freeDiff=full)
def export():
    dec,real=free()
    z=read(R/'stats.json');z['calibration']=read(R/'calib_stats.json');z['greedy']=real
    z['run']='P4769/llama/'+sha(R/'seal.json')[:16];z['groups']=groups;z['classDetail']=read(R/'classes.json')
    z['interpretation']=dict(scope='Llama-3.1-8B base, English constrained category tasks',route='role-sensitive format signal with position dependence, no robust joint compliance',stage='fixed histories give evidence at space, digit and dot. category selection is unresolved',caveat='calibration is exploratory after primary results')
    write(R/'conclusion.json',z)
    tr=np.load(M/'train.npz');extra=read(R/'calib_input.json')
    C=R/'calib';cx=dict(np.load(C/'scores.npz'));ct=np.load(C/'natural.npz')['top']
    with (R/'case_results.jsonl').open('w',encoding='utf8')as stream:
        for panel,rs,inp,a,tops in [('primary',rows,doc,raw,nat),('calibration',extra['rows'],extra,cx,ct[:,:,].reshape(-1,4,3)[:,:,0])]:
            for j,r in enumerate(rs):
                q=j-N if panel=='primary'else j
                obs=tr if q<0 else a
                h=q if q>=0 else j
                sl=slice(h*4,h*4+4)
                v=dict(panel=panel,row=j,run=z['run'],**r,ids=inp['seq'][j],regions=inp['reg'][j],
                    readoutRow=h,source='train'if q<0 else 'scores',natural=obs['top'][sl,0].tolist()if q<0 else tops[q].tolist(),
                    decode=({k:y['ids']for k,y in dec.get(j,{}).items()}if panel=='primary'else {}),
                    top=obs['top'][sl,...,0].tolist(),m=obs['m'][sl].tolist(),category=obs['category'][sl].tolist(),
                    stageLP=[obs['lp'][4*h+k,...,k].tolist()for k in range(3)])
                stream.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n')
    release.mkdir(exist_ok=True,parents=True)
    ranks=dict(np.load(M/'ranks.npz'));units=raw['units'].tolist()
    stages0=['space','one','dot','category']
    names=stages0+['ctrl_'+v for v in stages0]+['union','matched','P4767_pair']
    nodes={}
    with (release/'ranking.csv').open('w',encoding='utf8',newline='')as fp:
        w=csv.writer(fp);w.writerow(['B31_unit',*stages0,'meanAbsoluteWrite'])
        for u,size in enumerate(ranks['meanAbs']):w.writerow([u,*ranks['scores'][:,u],size])
    with (release/'response.csv').open('w',encoding='utf8',newline='')as fp:
        w=csv.writer(fp);w.writerow(['unit','frame','activeList','stage','n','zMean','negative','highRow','lowRow','listCutAbsDelta'])
        for c,u in enumerate(units):
            node=nodes['B31/U'+str(u)]=dict(column=c,memberOf=[k for k,g in zip(names,groups)if u in g],rankScores=ranks['scores'][:,u].tolist(),individualFreeArms=[i for i,v in enumerate(real['extra'])if v==[u]])
            for fr in [0,1]:
                for ac in [0,1]:
                    i=i0[b&(frame==fr)&(active==ac)]
                    for j,k in enumerate(stages0):
                        q=i*4+j;v=raw['z'][0,q,c]
                        w.writerow([u,fr,ac,k,len(i),v.mean(),(v<0).sum(),N+i[v.argmax()],N+i[v.argmin()],abs(raw['z'][ix('list'),q,c]-v).mean()])
    parent=base/'p4768/llama.json'
    nodes['B14/H12']=dict(primary='list',peer='B14/H26',sources=['other','short','list','shortRole','listRole'],readout='last query, pre o_proj')
    nodes['B14/H26']=dict(primary='peer',scope='O-matched')
    write(release/'llama.json',dict(model='llama',schema='native-1.7',snapshot=read(parent)['snapshot'],run=z['run'],
       parent=dict(path='../p4768/llama.json',sha=sha(parent)),nodes=nodes,groups={k:dict(ids=['B31/U'+str(u)for u in v])for k,v in zip(names,groups)},
       links={k:{h:z[k][h]for h in ['listRole','vsPeer','mass','recovered','stages']}for k in ['instruction','follow']},classDetail=z['classDetail'],greedyLocal=z['greedy']['local'],
       arms=arms,scope='zero based, pre Down product, fixed histories 0 to 3, greedy updates separate',
       verdict=z['interpretation'],evidence={k:sha(R/k)for k in ['case_results.jsonl','conclusion.json','main/scores.npz','main/lock.json','decode/held.json','calib/scores.npz','verified.json','seal.json','decode_seal.json','calib_seal.json']}))
    print(z['run'],real['freeDiff'])
    for k,a in real['counts'].items():print(k,a['n'],a['numbered'],a['category'],a['numberAndCorrect'],a['repeat'])
    for k,a in real['local'].items():print(k,a['n'],a['nobj'],np.round(a['meanDrop'][:8],3))
if __name__=='__main__':export()
