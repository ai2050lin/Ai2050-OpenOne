"""CPU-only P4461 audit. Preserve the stopped attempt and cross-check donor direction without recomputing GPU fields."""
import p4461_run as c
import p4461_natural as n
import p4461_split as b
import p4461_resume as u
import p4461_matched as j
import p4461_heads as h
import p4461_head_score as hs
from p4461_run import (np,Path,src,read,need,file_sha,digest,check_write,host,a,r,
    validate_plan,FRAME,ROOT,f64,LAYERS)
tab=r.verify.tab

def manifest(module):
    plan=module.design()[0]
    pf=read(module.PF)
    need(read(module.ROOT/'plan.json')==plan and digest(plan)==pf['plan_sha256'] and
        validate_plan(plan)==(pf['acquisition_key'],pf['analysis_key']),'preflight')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('completed','running') for m in pf['matches']),'duplicate')
    index=read(module.D/'index.json')
    need(index['run_id'] is None and index['files']==src.inventory(module.D),'local files')
    need(index['state']==('failed' if module==c else 'completed'),'state')
    if module in (u,c,h):
        v=read(module.D/'runtime.json')
        need(v['plan']==file_sha(module.PLAN) and v['receipt']==file_sha(module.PF) and
             v['snapshot']==read(module.D/'questions.json')['snapshot'],'identity')
    return dict(folder=str(module.D.relative_to(ROOT).as_posix()),module=module.__name__,status=index['state'],
       start=index['start'],end=index['end'],index=file_sha(module.D/'index.json'),plan=digest(plan),
       id=pf['preflight_id'],preflight=file_sha(module.PF),candidates=len(pf['matches']),historical=len(pf['historical_matches']))

def close(x,y):
    need(bool(np.isclose(x,y,rtol=1e-10,atol=1e-10)),str((x,y)))

def check_boundaries():
    q=read(u.D/'questions.json')
    controls=read(u.D/'selection.json')
    rows=tab(u.D/'cases.csv')
    paired=tab(j.D/'cases.csv')
    res=tab(j.D/'comparison.csv')
    outputs=tab(u.D/'tokens.csv')
    need(len(rows)==1600 and len(paired)==760,'count')
    scores={}
    label={}
    for code in c.ARMS:
        with np.load(u.D/(code+'_logits.npz')) as f:
            ids=np.array(sum(q['design']['choices'],[]))
            wei=np.isin(ids,q['design']['choices'][q['design']['colors'].index('white')])
            logits=f['raw'].astype(float)
            vals=logits[:,wei].max(1)-logits[:,~wei].max(1)
            need(np.array_equal(vals,[float(x[code+'_M']) for x in rows]),'white')
            scores[code]=f['scores']
        label[code]=np.where(scores[code][:,13]>scores[code][:,14],scores[code][:,11],-1)
    summaries=[]
    for layer in LAYERS:
        record=dict(layer=layer)
        for k in 'PN':
            donor=np.array(controls[k])
            code=k+str(layer)
            active=np.concatenate([ix for name,ix in FRAME.items() if name!='S'])
            valid=(label['base']!=-1)&(label['base'][donor]!=-1)&(label['base']!=label['base'][donor])
            use=active[valid[active]]
            sub=[x for x in outputs if x['kind']==k and int(x['layer'])==layer and x['frame']!='S']
            for v,tally in [('strict_changed',len(use)),('donor',int((label[code][use]==label['base'][donor[use]]).sum())),
                     ('original',int((label[code][use]==label['base'][use]).sum()))]:
                need(sum(int(x[v]) for x in sub)==tally,'token count')
                record[k+'_'+v]=tally
            for metric in ['M','z']:
                actual=[]
                vprime=[]
                for name,ix in FRAME.items():
                    if name=='S':continue
                    for pair_id,(i,jj) in enumerate(controls['pairs']):
                        for o,order in enumerate(['NP','PN']):
                            subrows=ix.reshape(80,2,2)[[i,jj],o].ravel()
                            def calc(key):
                                return sum(t*float(rows[iv][key+'_'+metric]) for t,iv in zip([1,-1,-1,1],subrows))
                            actual.append(calc('base'))
                            vprime.append(calc(code))
                ratio=np.linalg.norm(np.array(vprime)+actual)/(2*np.linalg.norm(actual))
                v=[x for x in res if x['frame']=='long' and x['order']=='all' and x['metric']==metric and int(x['layer'])==layer]
                need(len(v)==1,'unique')
                close(ratio,float(v[0][k]))
                record[k+'_'+metric]=float(ratio)
        summaries.append(record)
    src.write_csv(ROOT/'boundary_summary.csv',summaries)

def check_heads():
    _,q,sel,maps=h.design()
    chosen=h.choose(sel,maps)
    host.write(h.D,*hs.score(q,sel,chosen),first=False)
    t=tab(h.D/'pairs.csv')
    table=[]
    for k in 'PN':
        other='N' if k=='P' else 'P'
        need(len({(i,head) for i in h.LAYERS for head in h.heads(chosen,k+'top',i)})==8,'selection')
        for i in h.LAYERS:
            need(sorted(h.heads(chosen,k+'top',i)+h.heads(chosen,k+'rest',i))==list(range(40)),'partition')
            need(h.heads(chosen,k+'other',i)==h.heads(chosen,other+'top',i),'other')
        for metric in ['z','M','colors']:
            sub=[v for v in t if v['order']=='all' and v['kind']==k and v['metric']==metric]
            need(len(sub)==4,'coverage')
            table.append(dict(kind=k,metric=metric,
               **{tag+'_'+opt:fn(float(v[tag]) for v in sub) for tag in ('all_error','one','top','rest','other','share')
                  for fn,opt in [(min,'min'),(max,'max')]}))
    src.write_csv(ROOT/'head_summary.csv',table)

def main():
    check_write(ROOT,2**30)
    print('source checks',flush=True)
    u.verify_data()
    runs=[]
    for module in (c,u,n,b,j,h):
        print('recompute',module.__name__,flush=True)
        runs.append(manifest(module))
        _,q,selection,*_=module.design()
        if module==u:u.evaluate(q,selection,False)
        if module in (n,b,j):module.compute(q,selection,False)
        if module==h:check_heads()
    check_boundaries()
    need(runs[0]['end']<runs[1]['start'] and runs[1]['end']<runs[-1]['start'],'serial')
    a.freeze(ROOT/'verification.json',dict(runs=runs,boundary=file_sha(ROOT/'boundary_summary.csv'),
        heads=file_sha(ROOT/'head_summary.csv'),previous=c.PRIOR,verifier=file_sha(Path(__file__)),
        scope='same machine, stopped then resumed, no registration or upload'))
    print('P4461 verified',file_sha(ROOT/'verification.json'))

if __name__=='__main__':main()
