from p4791_late import *
def auditlate():
    p=L/'glm';mat=read(L/'panel.json');d=read(p/'outputs.json');doc=read(L/'glm.json')
    old=read(R/'glm/outputs.json')[::7];tr=np.load(p/'trace.npz')
    ix=tr['keep'].tolist().index(1925);w=col(36,tr['keep']);z=tr['z0'].astype(float)
    ix9=[tr['keep'].tolist().index(k)for k in doc['shared']]
    log=tr['scores'];ids=tr['competitors'];dl=tr['delta'];before=lines(R)[::7]
    errs=[];out=[];natural=[];panels=[];ae=[]
    for j,x in enumerate(mat):
        i=x['item'];v=old[i];n=x['n'];a=d[5*j:5*j+5];assert v['tokens'][:n]==x['prefix']
        assert doc['seq'][j]==readseq[i]+x['prefix']
        assert a[0]['tokens'][0]==v['tokens'][n]
        errs.append(abs(a[0]['logit'][0]-v['logit'][n]))
        unit=z[2,j,ix]*w[:,ix];full=w[:,ix9]@z[2,j,ix9]
        s=[]
        for k,(b,val) in enumerate(zip(a,[np.zeros_like(unit),unit,unit,full,full-unit])):
            assert b['seq']==j and b['tokens'] and tk.decode(b['tokens'],skip_special_tokens=True)==b['text']
            ae.append(abs(np.linalg.norm(val)-dl[j*5+k])/(1+np.linalg.norm(val)))
            for u,l in [(b['tokens'][0],b['logit'][0]),b['rival'][0]]:ae.append(abs(float(log[j*5+k,np.searchsorted(ids,u)])-l))
            r=dict(**x,position=len(doc['seq'][j])-1,condition=tk.decode(doc['seq'][j]),arm=b['arm'],first=b['tokens'][0],top=b['lead'],runner=tk.decode([b['rival'][0][0]]),logit=b['logit'][0],lead=b['logit'][0]-b['rival'][0][1],oldGate=before[i]['gate'],gate=z[0,j,ix],up=z[1,j,ix],z=z[2,j,ix],answer=x['stem']+b['text'],stop=b['stop'])
            s.append(r);out.append(r)
        panels.append(dict(zip([t['arm']for t in s],s)))
        natural.append(a[0]['tokens'][:len(v['tokens'])-n]==v['tokens'][n:])
    stats=dict(run=sha(p/'done.json'),n=len(out),stem=len(mat),replay=max(errs),audit=max(ae),path=sum(natural),stop=dict(collections.Counter(x['stop']for x in out)),forms=[])
    print(stats);assert max(ae+errs)<.01
    for f in (1,2,3):
        a=[b for b in panels if b['raw']['form']==f];q=[b['raw'] for b in a]
        flower=lambda k:[x[k]for x in q if x['group']=='flower']
        inf=dict(f=f,n=len(q),nf=len(flower('gate')),old=np.median(flower('oldGate')),now=np.median(flower('gate')),auc=auc(flower('gate'),[x['gate']for x in q if x['group']!='flower']),complete=sum(map(complete,q)))
        for arm in ['off','ctrl','nine','alone']:
            inf[arm]=[sum(changed(x['raw'],x[arm])for x in a),sum(damage(x['raw'],x[arm])for x in a)]
        inf['rescue']=sum(damage(x['raw'],x['nine']) and recovered(x['raw'],x['alone']) for x in a)
        print(inf);stats['forms'].append(inf)
    save(L/'cases.csv',out);write(L/'conclusion.json',stats)
    with (L/'case_results.jsonl').open('w',encoding='utf8')as g:
        for x in out:print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=g)
    for x in panels:
        if any(changed(x['raw'],x[k])for k in ['off','ctrl','nine']):print(x['raw']['item'],[r['answer']for r in x.values()])
if __name__=='__main__':
    readseq=read(R/'glm.json')['seq'];auditlate()
