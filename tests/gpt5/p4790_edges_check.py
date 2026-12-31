"""Audit supplemental cases, count token recovery separately from full original-text recovery."""
from p4790_edges import *
from p4790_stats import grid
def main():
    p=T/'glm'
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    d=read(p/'outputs.json');tr=np.load(p/'trace.npz')
    dx,sc,cf=planned()
    assert np.allclose(dx,tr['change']) and np.allclose(cf,tr['coef'])
    assert len(design(rows))==len(d)
    g=grid(R);x=grid(H);cl=list(doc['labels']);L=tr['labels0']
    sr=tr['scores'];ix=tr['competitors'];top=[];norm=[];replay=[];values=[]
    down=read_down('glm',doc['shared'])
    z=tr['z0'][2][:,[tr['keep'].tolist().index(k) for k in doc['shared']]]
    for j,(t,y)in enumerate(zip(d,design(rows))):
        for k in 'seq row form source arm'.split():assert t[k]==y[k]
        i=t['row'];f=t['form'];s=t['seq'];a=t['arm'];src=t['source'];u=src//2 if src!=None else None
        raw=g[i,f,'raw',None];ko=g[i,f,'off',None]
        assert tk.decode(t['tokens'],skip_special_tokens=True)==t['text']
        assert len(t['tokens'])==len(t['logit'])==len(t['lp'])==len(t['rival'])<=18 and t['stop'] in ('limit','EOS','boundary')
        assert all(v>=b[1]for v,b in zip(t['logit'],t['rival']))
        for k,v in [(t['tokens'][0],t['logit'][0]),t['rival'][0]]:top.append(abs(float(sr[j,np.searchsorted(ix,k)])-v))
        flower,plant=[float(L[j,cl.index(k)])for k in ('flower','plant')];gap=flower-plant
        own=z[s]@down.T;v=cf[j]@down.T
        if src!=None:norm.append(abs(np.linalg.norm(v)-np.linalg.norm(own))/(1+np.linalg.norm(own)))
        if a!='active':assert np.max(abs(own+dx[j]-v))<.0001
        key=(i,f,a,u);ref=x.get(key,g.get(key))
        if ref:
            assert t['lead'].strip()==ref['top']
            replay.append(abs(ref['gap']-gap))
        values.append(dict(case=j,row=i,name=rows[i]['name'],form=f,prompt=rows[i]['prompts'][f],arm=a,source=src,donor=rows[u]['name']if u!=None else '',answer=t['text'],stop=t['stop'],top=t['lead'].strip(),flower=flower,plant=plant,gap=gap,change=gap-raw['gap'],recovery=gap-ko['gap'],sameFirst=t['lead'].strip()==raw['top'],sameText=raw['answer']==t['text'] and t['stop']!='limit'))
    assert max(top)<.01 and max(replay)<.01 and max(norm)<.0001
    save(T/'cases.csv',values)
    with (T/'case_results.jsonl').open('w',encoding='utf8')as f:
        for line in values:print(json.dumps(line,ensure_ascii=False),file=f)
    stats=dict(n=len(d),run=sha(p/'done.json'),top=max(top),maxReplay=max(replay),overlap=len(replay),norm=float(max(norm)),stop=dict(collections.Counter(x['stop']for x in d)))
    print(stats)
    cats=read(H/'summary.json')['categories']
    detail=[];units=[];branches=[]
    for i in rec:
        for f in [0,1]:
            ds=[x for x in values if x['row']==i and x['form']==f];by={x['arm']:x for x in ds}
            if by['off']['sameFirst']:continue
            r=dict(row=i,form=f,name=rows[i]['name'],raw=by['raw']['answer'],off=by['off']['answer'],ctrl=by['active']['answer'])
            for k,ids in cats.items():
                part=[x for x in ds if x['arm']=='joint' and x['source']//2 in ids]
                r[k+'First']=sum(x['sameFirst']for x in part);r[k+'Text']=sum(x['sameText']for x in part)
            for u in doc['shared']:
                m=by['remove'+str(u)];v=by['alone'+str(u)]
                units.append(dict(row=i,form=f,name=rows[i]['name'],unit=u,remove=m['answer'],alone=v['answer'],firstLost=not m['sameFirst'],textLost=not m['sameText'],firstRescue=v['sameFirst'],textRescue=v['sameText'],removedChange=m['change'],aloneGain=v['recovery']))
            r['lost']=[x['unit']for x in units if x['row']==i and x['form']==f and x['textLost']]
            r['restored']=[x['unit']for x in units if x['row']==i and x['form']==f and x['textRescue']]
            detail.append(r);print(r)
    for name in ['M29','M22','A29']:
        for b in ['G','U','GU']:
            arm=name+b;v=[x for x in values if x['arm']==arm]
            agg=dict(arm=arm,n=len(v),changed=sum(not r['sameFirst'] for r in v),textDiff=sum(not r['sameText'] for r in v),meanAbs=float(np.mean([abs(r['change'])for r in v])),BminusC=float(np.mean([r['change']*(1 if r['source']//2 in strict[::2]else -1)for r in v])*2))
            branches.append(agg);print(agg)
    save(atlas/'unitTest.csv',units);save(atlas/'pathTest.csv',branches);save(T/'outcomes.csv',detail)
    write(T/'conclusion.json',dict(audit=stats,examples=detail,branches=branches))
if __name__=='__main__':main()
