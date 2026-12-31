from p4767_score import *
B=R/'bridge';G=R/'decode'
def summarize():
    b=dict(np.load(B/'sources.npz'));cond=read(B/'conditions.json')
    assert np.allclose(b['mass'].sum(1),1,atol=1e-5)
    changes={}
    for j,key in enumerate(cond['arms']):
        changes[key]=dict(negative=(b['up'][:,j]<0).sum(0).tolist(),
            change=(b['up'][:,j]*b['up'][:,0]<0).sum(0).tolist(),
            gap=ci(b['gap'][:,j]-b['gap'][:,0]),error=ci(abs(b['gap'][:,j]-b['gap'][:,0])),
            flips=int((b['ids'][:,j,0]!=b['ids'][:,0,0]).sum()))
    path=dict(conditions=changes,mass={k:ci(b['mass'][:,i])for i,k in enumerate(cond['regions'])},
         byLanguage={k:float(b['mass'][lang==i,3].mean())for i,k in enumerate(LANG)},min=float(b['mass'][:,3].min()),
         nonlinear=ci(abs(b['gap'][:,4]-b['gap'][:,0])-abs(b['gap'][:,3]-b['gap'][:,0])))
    groups={'embedding':v['base']}
    for j in range(32):
        groups['B'+str(j)+'attn']=v['heads'][:,j].sum(1)
        if j<31:groups['B'+str(j)+'mlp']=v['mlps'][:,j,0]
    clean=sum(groups.values())
    peak=float(abs(clean*v['scale']-np.c_[v['gate'],v['up']]).max());assert peak<.002
    groups['B31H14_included']=v['heads'][:,31,14]
    ii=allidx[nl==0];jump=clean[ii+1]-clean[ii]
    def parts(a):
        return dict(mean=a.mean(0).tolist(),absMean=abs(a).mean(0).tolist(),colon=a[ii].mean(0).tolist(),
             newline=a[ii+1].mean(0).tolist(),paired=(a[ii+1]-a[ii]).mean(0).tolist())
    sources={k:parts(q)for k,q in groups.items()};sources['total']=parts(clean)
    write(R/'projection.json',sources)
    with (R/'projection.csv').open('w',encoding='utf-8-sig',newline='')as out:
        w=csv.writer(out);w.writerow(['term','contrast','gate4790','gate5099','up4790','up5099'])
        for k,x in sources.items():
            for label,a in x.items():w.writerow([k,label,*a])
    path.update(preRMSerror=peak,negativeGate=(c['g'][:,0]<0).sum(0).tolist(),sameLength=int(sum(len(seq[i+D])==len(seq[i+D+1])for i in ii)),
        identicalPrefix=int(sum(seq[i+D][:-1]==seq[i+D+1][:-1]for i in ii)))
    print('path',path['mass'],path['nonlinear'],path['sameLength'],path['identicalPrefix'])
    print('changes',[(k,changes[k]['change'],round(changes[k]['error'][0],5),changes[k]['flips'])for k in ['off','onlylast','noobject','nolast','mlpOff','mlpOffHeadFixed']])
    for j in (2,3):
        print('origin',j,sources['total']['paired'][j],sorted([(k,round(sources[k]['paired'][j],4))for k in groups],key=lambda a:-abs(a[1]))[:6])
    db=read(R/'report.json')
    _,records=decode()
    rescue={}
    for key in ('control','mean','hs14'):
        cp=lambda r: r['clean']['ids']==r[key]['ids']
        correct=lambda r: r['clean']['ids']==r['off']['ids']
        wins=[i for i,y in records.items()if not correct(y) and cp(y)]
        rescue[key]=dict(recovered=len(wins),newLoss=sum(correct(y) and not cp(y)for y in records.values()),
          mismatched=int(np.any(c['applied'][wins,arms.index(key)]*v['z'][wins]<0,axis=1).sum()))
    print('rescue',rescue)
    db.update(phase=4767,model=d['model'],replay=read(root/'check.json'),selection=read(root/'lock.json'),bridge=path,sequenceRescue=rescue,
        limits=['Prompt interventions only','8-token greedy prefixes, not semantic truth','Unseen objects within constructed panel; secondary bridge uses same items','No general-purpose semantic unit claim'])
    write(R/'conclusion.json',db)
    fc=read(G/'forecast.json');tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    jj={i:j for j,i in enumerate(fc['heldRows'])}
    tr=read(G/'training.json');samples={a['pos']:a for a in tr}
    training=np.load(root/'train.npz')
    with (R/'case_results.jsonl').open('w',encoding='utf8')as output:
        for k,r in enumerate(rows):
            a=dict(row=int(order[k]),internal=k,case=r,ids=seq[k],model='llama')
            if k<D:
                a.update(natural={key:training[key][k].tolist() for key in ('ids','logit','gap','gate','up','z')},decode=samples.get(k))
            else:
                i=k-D
                a.update(held=i,arms={key:[int(c['ids'][i,j,0]),tk.decode([int(c['ids'][i,j,0])],skip_special_tokens=False),float(c['gap'][i,j]),float(c['sp'][i,j]),*[c[z][i,j].tolist()for z in ('g','u','z','applied')]]for j,key in enumerate(arms)},
                 prediction={key:[pred['pred'][j,i].tolist(),int(pred['winner'][j,i]),int(pred['near'][j,i])]for j,key in enumerate(['lex','emb','hs8','hs14'])},
                 source={key:[b['up'][i,j].tolist(),float(b['gap'][i,j]),int(b['ids'][i,j,0])]for j,key in enumerate(cond['arms'])},mass=b['mass'][i].tolist(),
                 decode=records.get(i),predictedIDs=[o[jj[i]]for o in fc['predictions']]if i in jj else None)
            output.write(json.dumps(a,ensure_ascii=False,allow_nan=False)+'\n')
    release.mkdir(exist_ok=True)
    parent=base/'p4766/llama.json';prev=read(parent)
    units={}
    for j,u in enumerate(UNITS):
        key='B31/U'+str(u)
        units[key]=dict(memberOf=['P4766.format','P4767.pair'],structural=prev['nodes'][key]['structural'],column=j,
            negative=int((v['z'][:,j]<0).sum()),newlineFlips=db['newline']['changed'][j],solo=db['by']['all']['only'+str(u)+'off'],
            forecast=db['forecast']['frame1']['hs14']['sign'][j],controls=['B31/U'+str(d['control'][j])])
    units['B31/H14']=dict(memberOf=['P4767.upstream'],kv=3,sources=path['mass'],causal=changes,selected='discovery proxy, not a full derivative')
    units['B30/MLP']=dict(memberOf=['P4767.upstream'],causal=changes['mlpOff'],withHeadHeld=changes['mlpOffHeadFixed'])
    doc=dict(model='llama',schema='native-1.5',snapshot=prev['snapshot'],run='P4767/llama/'+sha(root/'plan.json')[:16],
      parent=dict(release='p4766',sha=sha(parent),group='P4766.format'),scope='prompt.last, step zero, B31 down_proj input and antecedents, zero-based',
      groups={'P4767.pair':dict(ids=list(units)[:2],arm='off'),'P4767.upstream':dict(ids=list(units)[2:],arm='joint')},
      nodes=units,links=dict(pressure=db['paired']['all'],bridge=path,rescue=rescue),legend=['winner','piece','space gap','space log p','gate','up','natural z of arm','applied z'],
      examples=[732,733],arms=arms,evidence=dict(root=str(R.relative_to(ROOT)),cases=sha(R/'case_results.jsonl'),summary=sha(R/'conclusion.json'),source=sha(B/'sources.npz')),
      verdict='Context-sensitive competition. Self-position H14. Pair fails to rescue most upstream damage. Output recovery permits wrong signs.')
    write(release/'llama.json',doc)
if __name__=='__main__':summarize()
