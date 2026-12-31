"""Node-specific corroboration, lexical overlap excluded. Group effect already seen in P4789."""
from p4790_hold import *
from p4790_audit import save,read_down,tk
from p4789_judge import grade
def check():
    p=V/'glm';rows=read(V/'panel.json');doc=read(V/'glm.json')
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    tr=np.load(p/'trace.npz');d=read(p/'outputs.json');spec=design(rows)
    assert len(d)==len(spec)==3280
    old=read(prev/'glm/outputs.json');oldtr=np.load(prev/'glm/trace.npz')
    ref={(x['seq'],x['arm']):j for j,x in enumerate(old)}
    labs=list(doc['labels']);i=labs.index('flower');j=labs.index('plant')
    oldgap=oldtr['labels0'][:,i]-oldtr['labels0'][:,j];gap=tr['labels0'][:,i]-tr['labels0'][:,j]
    z=tr['z0'];ix=list(tr['keep']);ki=ix.index(1925);ci=ix.index(7888);units=[ix.index(k)for k in doc['shared']]
    down=read_down('glm',list(map(int,ix)))
    one=z[2,:,ki,None]*down[:,ki];ct=z[2,:,ci,None]*down[:,ci]
    group=z[2][:,units]@down[:,units].T;u=tr['rawGU'][:,10]
    assert np.max(abs(u-z[1,:,ki]))<.001
    scores=tr['scores'];cols=tr['competitors'];delta=tr['delta'];res=[];log=[];rep=[];norm=[]
    for n,(x,b)in enumerate(zip(d,spec)):
        for k in 'seq form row arm'.split():assert x[k]==b[k]
        s=x['seq'];r=rows[x['row']];a=x['arm']
        assert doc['seq'][s]==tk.encode(r['prompts'][x['form']]).ids and x['text']==tk.decode(x['tokens'],skip_special_tokens=True)
        assert len(x['tokens'])==len(x['rival'])==len(x['logit'])==len(x['lp'])<=18 and x['stop']in ('limit','EOS','boundary')
        assert all(v>=t[1]for v,t in zip(x['logit'],x['rival']))
        for k,l in [(x['tokens'][0],x['logit'][0]),x['rival'][0]]:log.append(abs(float(scores[n,np.searchsorted(cols,k)])-l))
        # P4789 active subtracts nine controls, this run only 7888. Protocol matches raw and off only.
        if a in ('raw','off') and (s,a)in ref:
            o=ref[s,a];assert x['tokens'][0]==old[o]['tokens'][0]
            rep.append(float(abs(gap[n]-oldgap[o])))
        goal={'raw':0,'off':np.linalg.norm(group[s]),'remove':np.linalg.norm(one[s]),'active':np.linalg.norm(one[s]),'alone':np.linalg.norm(one[s]-group[s])}[a]
        norm.append(float(abs(goal-delta[n])/(1+goal)))
        h,grade1=grade(r,x)
        res.append(dict(case=n,seq=s,row=x['row'],name=r['name'],group=r['group'],value=r['value'],form=x['form'],prompt=r['prompts'][x['form']],arm=a,answer=x['text'],stop=x['stop'],first=x['tokens'][0],top=x['lead'].strip(),rival=tk.decode([x['rival'][0][0]]),lead=x['logit'][0]-x['rival'][0][1],gap=float(gap[n]),gate=float(z[0,s,ki]),up=float(u[s]),activation=float(z[2,s,ki]),clause=h,grade=grade1))
    assert max(norm)<.0001 and max(rep)<.01 and max(log)<.01
    save(V/'cases.csv',res)
    with (V/'case_results.jsonl').open('w',encoding='utf8')as f:
        for row in res:print(json.dumps(row,ensure_ascii=False),file=f)
    summary=[];by=[]
    for n in range(0,len(res),5):
        a,b,c,d,e=res[n:n+5]
        same=lambda x:x['stop']!='limit'and a['stop']!='limit'and x['answer']==a['answer']
        lost=b['first']!=a['first'];node=c['first']!=a['first'];ctrl=e['first']!=a['first']
        full=lost and 'limit' not in [a['stop'],b['stop']]
        reproduce=full and b['answer']==c['answer']and c['stop']!='limit'
        rescue=full and same(d)
        v=a['gap']-c['gap']
        by.append(dict(name=a['name'],value=a['value'],form=a['form'],seq=a['seq'],raw=a['answer'],off=b['answer'],remove=c['answer'],alone=d['answer'],active=e['answer'],rawLead=a['lead'],gate=a['gate'],up=a['up'],z=a['activation'],effect=v,signMatch=v*a['up']>0,positive=v>0,positiveUp=a['up']>0,positiveGate=a['gate']>0,groupFlip=lost,nodeFlip=node,ctrlFlip=ctrl,full=full,reproduce=reproduce,rescue=rescue,both=rescue and reproduce,extra=node and not lost))
    save(atlas/'replication.csv',by)
    for f in (0,1):
        for cat in ('all','flower','other'):
            r=[x for x in by if x['form']==f and (cat=='all'or (x['value']=='flower')==(cat=='flower'))]
            summary.append(dict(form=f,category=cat,n=len(r),names=len(set(x['name']for x in r)),**{k:sum(int(x[k])for x in r)for k in list(r[0])[14:]}))
    audit=dict(n=len(res),run=sha(p/'done.json'),replays=len(rep),replayMax=max(rep),logitMax=max(log),norm=max(norm),stop=dict(collections.Counter(x['stop']for x in res)))
    print(audit);print(summary)
    write(V/'conclusion.json',dict(audit=audit,summary=summary))
if __name__=='__main__':check()
