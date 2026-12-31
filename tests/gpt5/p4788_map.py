"""Native atlas: actual content timing and cross-word geometry. Diagnostics are not held-out prediction."""
from p4788_stats import *
def save(path,records):
    with path.open('w',encoding='utf-8-sig',newline='')as h:
        if records:
            c=csv.DictWriter(h,fieldnames=records[0]);c.writeheader();c.writerows(records)
def relative(x,y,group):
    # Cross-form similarity of different objects. Average receiver first.
    mat=[]
    for z in [x.astype(float),y.astype(float)]:
        z=z-z.mean(0);mat.append(z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-10))
    r=mat[0]@mat[1].T;v=np.array(group)
    same=v[:,None]==v[None,:];diff=~same
    np.fill_diagonal(same,False)
    ok=(same.sum(1)>0)&(diff.sum(1)>0)
    if not ok.any():return dict(n=0,delta=None)
    val=(r*same).sum(1)[ok]/same.sum(1)[ok]-(r*diff).sum(1)[ok]/diff.sum(1)[ok]
    return dict(n=int(ok.sum()),delta=float(val.mean()))
def atlas_one(tag):
    p=R/tag;doc=read(R/f'{tag}.json');block=doc['model']['blocks']-4
    tk=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    d=data(tag);g=table(d);q=table(d,'qa');st=read(p/'stats.json')
    trace=np.load(p/'trace.npz');lock=np.load(p/'lock.npz')
    z0,z1=trace['z0'],trace['z1'];key1=dict(zip(*trace['index1']))
    labels=list(doc['labels']);kept={j:i for i,j in enumerate(trace['keep'])}
    unit=[];rel=[];tokens=[];cases=[];totals=[]
    lookup={};groups=lock['groups'];ctrl=lock['ctrl'];old_ids=lock['old'];norm=lock['norm']
    for a in range(3):
        objs=[i for i in test if rows[i]['task']==a]
        values=sorted({rows[i]['value']for i in objs})
        seed=[i for i,v in enumerate(lock['fit'])if rows[v]['task']==a]
        direction={v:lock['read'][next(i for i in seed if rows[lock['fit'][i]]['value']==v)]for v in values}
        lookup.update(direction)
        # For each discovery label, directional readout is relative to the mean label in this task.
        ix=[i for i in objs if g[i]['natural']['trigger']==1]
        directions=np.array([direction[rows[i]['value']]for i in ix])
        for k,group in [('candidate',groups[a]),('active',ctrl[a]),('old',old_ids[a])]:
            L=np.array([kept[j]for j in group])
            for step in range(2):
                arr=z0 if not step else z1
                select=[g[i]['natural']['seq']if not step else key1[g[i]['natural']['case']]for i in ix]
                H=arr[:,select][:,:,L]
                for rank,j in enumerate(group):
                    z=H[2,:,rank]
                    per={u:float(z[[rows[i]['value']==u for i in ix]].mean())for u in values if any(rows[i]['value']==u for i in ix)}
                    unit.append(dict(model=tag,block=block,task=tasks[a],group=k,step=step,rank=rank+1,unit=int(j),n=len(ix),
                         fitScore=lock['scores'][a,j],downNorm=norm[j],siluGate=H[0,:,rank].mean(),up=H[1,:,rank].mean(),mean=z.mean(),
                         sd=z.std(),peakRow=ix[int(abs(z).argmax())],peak=z[int(abs(z).argmax())],
                         aligned=((z-z.mean())*directions[:,j]).mean(),meanByReference=json.dumps(per)))
        # Same already emitted token on the two prompts within and across facts.
        for lead in [['is'],['of'],['to','for']][a]:
            for which in ['visible','aligned']:
                sub=[i for i in objs if all(g[i][k]['lead'].strip()==lead and g[i][k]['trigger']==1 for k in ['natural','donor'])
                     and (which=='visible'or valid(g,i))]
                line=dict(task=a,lead=lead,subset=which,n=len(sub),geometry={})
                if len(sub)>1:
                    va=[rows[i]['value'] for i in sub]
                    f=np.array(sub)*2;r=f+1
                    s1=[key1[g[i]['natural']['case']] for i in sub];s2=[key1[g[i]['donor']['case']]for i in sub]
                    for j in [0,8,14,block]:
                        x,u=trace[f'h{j}'];y=trace[f'next{j}']
                        for name,h,l,m in [('object',x,r,f),('opening',u,r,f),('afterLead',y,s1,s2)]:
                            line['geometry'][name+str(j)]=relative(h[l],h[m],va)
                    for name,group in [('candidate',groups[a]),('active',ctrl[a]),('old',old_ids[a])]:
                        loc=[kept[j]for j in group]
                        for step,h,l,m in [(0,z0,r,f),(1,z1,s1,s2)]:
                            line['geometry'][name+str(step)]=relative(h[2,l][:,loc],h[2,m][:,loc],va)
                rel.append(line)

    # Every measured first and triggered position and actual onset. For later steps traces are indexed by active paths.
    margins={}
    for step in range(read(p/'audit.json')['steps']):
        ids,idx=trace[f'index{step}'];z=trace[f'z{step}'];dose=trace[f'dose{step}'];score=trace[f'labels{step}']
        for l,u in enumerate(ids):
            x=d[u];i=x['row'];r=rows[i];a=r['task'];v=r['value']
            if step not in [0,x['trigger'],x['onset']]or step>=len(x['tokens']):continue
            j=labels.index(v);others=[labels.index(w)for w in set(y['value']for y in rows if y['task']==a)if w!=v]
            other=max(sorted(others),key=lambda k:float(score[l,k]));m=float(score[l,j]-score[l,other])
            margins[u,step]=m
            row=z[:,idx[l]][:,[kept[n]for n in groups[a]]]
            dom=int(np.argmax(abs(row[2])*norm[groups[a]]));who=int(groups[a,dom])
            tokens.append(dict(row=i,case=u,style=x['style'],arm=x['arm'],name=r['name'],task=tasks[a],value=v,
                step=step,inputPos=len(doc['seq'][x['seq']])-1+step,trigger=x['trigger']==step,matched=x['onset']==step,
                dose=dose[l],unit=who,gate=row[0,dom],up=row[1,dom],z=row[2,dom],preWrite=abs(row[2,dom])*norm[who],
                priorToPatchRead=float(row[2]@lookup[v][groups[a]]),refLogit=score[l,j],rival=labels[other],rivalLogit=score[l,other],margin=m,
                outId=x['tokens'][step],out=tk.decode([x['tokens'][step]]),outLogit=x['logit'][step],
                runner=tk.decode([x['rival'][step][0]]),runnerLogit=x['rival'][step][1]))
    # Conditional on identical generated first token; also report the number excluded.
    for style,grid,idx in [('stem',g,st['all']['matched']),('qa',q,st['qa']['exact'])]:
        for i in grid:
            for k,x in grid[i].items():
                if k=='donor':continue
                j=grid[i]['natural'];at=j['trigger']
                cases.append(dict(style=style,row=i,object=rows[i]['name'],task=tasks[rows[i]['task']],label=x['label'],arm=k,eligible=i in idx,
                 reference=x['value'],question=x['prompt'].replace('\n',' / '),continuation=x['text'].strip(),stop=x['stop'],trigger=x['trigger'],onset=x['onset'],
                 donor=d[x['source']]['name'] if 'source'in x else '',applied=x.get('applied',''),case=x['case'],margin=margins.get((x['case'],x['trigger']),'')))
        for a in range(3):
            ids=[i for i in idx if rows[i]['task']==a]
            ks=['natural','open','content','both','energy']+(['lateEnergy','old'] if style=='stem'else [])
            def sameprefix(i):
                t0=grid[i]['natural']['trigger']
                return all(grid[i][k]['trigger']==t0 and grid[i][k]['tokens'][:t0]==grid[i]['natural']['tokens'][:t0] for k in ks)
            sub=[i for i in ids if sameprefix(i)]
            if not sub:continue
            mm=np.array([[margins[grid[i][k]['case'],grid[i][k]['trigger']] for k in ks] for i in sub])
            delta=mm-mm[:,0:1];inter=delta[:,3]-delta[:,1]-delta[:,2]
            totals.append(dict(style=style,attr=a,all=len(ids),rows=sub,n=len(sub),mean=dict(zip(ks,mm.mean(0).tolist())),
                          shifts=dict(zip(ks,delta.mean(0).tolist())),interaction=float(inter.mean()),absInteraction=float(abs(inter).mean()),
                          lexeme=sum(grid[i]['natural']['tokens'][grid[i]['natural']['trigger']]==doc['labels'][rows[i]['value']]for i in sub)))
    save(atlas/f'{tag}_units.csv',unit);save(atlas/f'{tag}_tokens.csv',tokens);save(p/'cases.csv',cases)
    write(atlas/f'{tag}.json',dict(model=tag,block=block,group=groups.tolist(),control=ctrl.tolist(),old=old_ids.tolist(),
      raw=sha(p/'done.json'),plan=sha(p/'plan.json'),lock=sha(p/'lock.npz'),geometry=rel,margin=totals))
    print(tag,'tokens',len(tokens),'overlap',[len(set(gg)&set(oo))for gg,oo in zip(groups,old_ids)])
    for y in totals:print(y['style'],y['attr'],y['n'],[round(v,3)for v in y['shifts'].values()],round(y['absInteraction'],3))
if __name__=='__main__':
    atlas.mkdir(exist_ok=True,parents=True)
    for tag in sys.argv[1:] or MODELS:atlas_one(tag)
