"""P4766 versioned native atlas, dense evidence is addressed by raw case index."""
from p4766_llscore import *
from p4766_audit import extra
def make():
    release.mkdir(exist_ok=True)
    gg=read(R/'glm_combined.json');q=read(R/'qwen_report.json');l=read(R/'llama_report.json')
    gs,g=gen()
    rr,d,(x,y)=rowsAndData()
    ext=read(R/'tail/full.json')
    tail={(b['origin'],b['row'],b['arm']):b for b in ext}
    for r in gs:
        extended=tail.get((r['origin'],r['row'],r['arm']))
        if extended:
            assert r['stop']=='limit' and extended['ids'][:48]==r['ids']
            r['extended']=extended
    summary={}
    for group in ('all','oldOff','oldClean','oldCtrl','new'):
        aa=[r for r in gs if group=='all'or group=='old'+r['arm'].capitalize()and r['origin']=='old'or group==r['origin']=='new']
        b=[r.get('extended',r)for r in aa]
        summary[group]=dict(n=len(b),stop=dict(collections.Counter(r['stop']for r in b)),withAnswer=sum(r['answer']in re.findall('[a-z]+',r['output'].split('<|end_of_text|>')[0].lower())for r in b))
    ok=y['ids'][-120:]==np.array(d['ref'][-120:])[:,None]
    l['formatOverlap']=dict(regained=int((ok[:,0]&ok[:,40]).sum()),gained=int((~ok[:,0]&ok[:,40]).sum()),unrecovered=int((ok[:,0]&~ok[:,40]).sum()))
    h=read(R/'history/report.json');direct=read(R/'readout.json')
    for z in ('clean','off','ctrl'):
        a=[r for r in gs if r['group']=='old'and r['arm']==z]
        g['old'][z]['oneDot']=sum(r['line']=='1.'and r['complete']for r in a)
    write(R/'tail_report.json',summary);write(R/'generation_report.json',g)
    print(summary)
    with (R/'case_results.jsonl').open('w',encoding='utf8')as stream:
        def emit(c):stream.write(json.dumps(c,ensure_ascii=False,allow_nan=False)+'\n')
        for k,t,offset in [('qwen',get('qwen'),0),('glm',get('glm'),0),('glm',extra(),6656)]:
            for i in range(len(t.rows)):
                a=t.case(i);a.update(row=i+offset,local=i,batch='extra'if offset else 'main');emit(a)
        tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
        for i,r in enumerate(rr):
            f,j=(x,i)if i<448 else (y,i-448)
            rec=dict(row=i,model='llama',seq=d['seq'][i],case=r,copy=d['ref'][i],syn=d['literal'][i],arms={})
            for a,arm in enumerate(d['arms'][:f['ids'].shape[1]]):
                v=int(f['ids'][j,a])
                rec['arms'][arm]=[v,tk.decode([v],skip_special_tokens=False),*[float(f[h][j,a])for h in ['lp','copy','syn','space','one']]]
            rec['generation']={b['arm']:b for b in gs if (b['origin']=='old'and i>=1600 and b['row']==r['word'])or (b['origin']=='new'and b['row']==i)}
            for arm,b in rec['generation'].items():
                assert b['seq']==rec['seq'] and b['ids'][0]==rec['arms'][arm][0]
            emit(rec)
    verdict=dict(qwen='Up polarity by selected color and conditional gain; joint damage not explained by trio Up alone.',
        glm='Matched non-article next-token competition; matching the reference is not equivalent to unique semantic correctness.',
        llama='Answer opening and conditional option preference. Discovery-defined subsets are not exclusive functional labels.')
    for k in MODELS:
        old=base/'p4765'/f'{k}.json';prior=read(old)
        db={a:prior[a]for a in ('model','snapshot','scope','groups','legend')}
        report=R/('glm_combined.json'if k=='glm'else f'{k}_report.json')
        db.update(schema='native-1.4',run=f'P4766/{k}/'+sha(R/k/'plan.json')[:16],parent=dict(release='p4765',sha=sha(old),group=prior['parent']['group']),
            evidence=dict(root=str(R.relative_to(ROOT)),cases=sha(R/'case_results.jsonl'),report=sha(report),raw={str(f.relative_to(R)):sha(f)for f in R.rglob('*.npz')if k in f.parts and 'failed'not in str(f)}),
            verdict=verdict[k],arms=read(R/f'{k}.json')['arms'],nodes={},pairs={},links={})
        for key,v in prior['nodes'].items():
            db['nodes'][key]={a:v[a]for a in ['memberOf','column','structural']if a in v}
        if k=='qwen':
            for c,v in q['sign'].items():
                db['nodes']['B34/U'+str(v['id'])].update(expected=c,conditional=v,allRows=read(R/'audit.json')[k]['counts'][c])
            db['links']=dict(changes=q['changes'],upstream=q['ci'],energyError=q['energy'])
            db['pairs']={'samePromptRole':[[i,i+1]for i in range(0,1792,2)]}
        if k=='glm':
            db['pairs']={'nonArticle':gg['pairs']};db['links']=gg['all']
            db['supplement']='P4766/glm/extra/'+sha(R/'extra/glm/plan.json')[:16]
        if k=='llama':
            db['legend']=['id','token','winnerLogP','copyLogP','synLogP','spaceLogP','oneLogP']
            for v in l['members']:
                ent=db['nodes'][v['unit']];ent['single']=v
                if v['group']!='rest':
                    aid='P4766.'+v['group'];ent['memberOf'].append(aid)
                    db['groups'].setdefault(aid,dict(ids=[],arm=v['group']+'Off'))['ids'].append(v['unit'])
            for u,val in direct.items():
                if u!='joint':db['nodes'][u]['direct']=val
            db.update(history=h,extended=summary,readout=direct['joint'])
            db['links']=l['arms'];db['generation']=g;db['generationRun']='P4766/generation/'+sha(R/'generation/plan.json')[:16]
            db['pairs']={'instruction':[[i,i+1]for i in range(0,1600,2)]}
        write(release/f'{k}.json',db)
    write(R/'conclusion.json',dict(phase=4766,scope='local only, fixed native groups',verdict=verdict,qwen=q,glm=gg,llama=l,generation=g,extended=summary,history=h,readout=direct))
if __name__=='__main__':make()
