from p4592_score import *
from p4592_completion import anchor_mat,estimate
import json
def audit():
    guard();checkseal()
    last='';stages={};stats0={}
    for name in ['dev1','test1','anchor1','rest1']:
        d=verify92(name);i=jsonread(d/'index.json')
        need(i['start']>last,'serial');last=i['end'];stages[name]=sha(d/'index.json')
        plan=jsonread(d.parent/'offline_plan.json')
        q=np.load(d/'cases.npy');z=np.load(d/'scores.npz')
        need(len(np.unique(q,axis=0))==len(q)==plan['design']['cases'],'case count')
        sel=(q[:,3]==0)&(q[:,4]==0)
        replay=abs(z['full'][q[sel,5]]-z['y'][sel]).max();err=z['dose'][:,:,3].max()
        need(np.isfinite(z['dose']).all()and err<.001 and replay<.0002,'quality')
        stats0[name]=[len(q),float(replay),float(err)]
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    main=jsonread(D/'panel.json');u=main['groups']
    for f in ['panel','anchorPanel']:
        for v in jsonread(D/(f+'.json'))['rows']:
            need(tk.encode(v['text']).ids==v['ids'] and v['start']==5 and v['end']+7==len(v['ids']),'row')
    need(len(set(v['family']for v in u[26:]))==48 and not set(fam9)&set(v['family']for v in u[26:]),'families')
    for s in ('dev','test'):
        selected=[v for v in u if v['split']==s]
        need(len(set(k for v in selected for k in v['ids']))==72,'objects')
    r=lambda s:jsonread(D/(s+'.json'))
    pr=np.load(D/'pred.npz')
    for k in ('A','B1','B2'):
        sv=np.linalg.svd(dc(pr[k]).transpose(0,3,1,2),compute_uv=False)
        need(sv[...,dict(A=0,B1=1,B2=2)[k]].max()<1e-5,'rank')
    for tag,t,free in [('test','equal',False),('test_free','free',True)]:
        y,x,f,_=tables('test',free)
        v=cent(y-x[:,None,None])
        h=np.eye(6)-np.ones((6,6))/6
        d0=h@v.transpose(0,3,1,2)@h
        sv=np.linalg.svd(d0,compute_uv=False)
        for n in [1,2]:
            tail=(sv[:,:,n:]**2).sum()/(sv**2).sum()
            need(abs(tail-r(tag+'Spec')['output']['eleven']['tails'][n-1][0])<1e-8,'spectrum')
        need(np.isfinite(d0).all() and np.allclose(d0,dc(v).transpose(0,3,1,2),atol=1e-9),'finite')
        for k in pr.files:
            z=pr[k]-v
            mses=[float((z*z).mean()),float(((h@z.transpose(0,3,1,2)@h)**2).mean())]
            for met,score0 in zip(['total','inter'],mses):
                need(abs(score0-r(t+'Score')['methods'][k][met]['mse'])<1e-8,'gain')
            need(int(((pr[k]+x[:,None,None]).argmax(-1)==y.argmax(-1)).sum())==r(t+'Score')['methods'][k]['correct'],'argmax')
    p=r('anchorSeal');check(D/'anchorPred.npz',p['pred'])
    need(p['time']<r('rest1/local/index')['start'],'seal time')
    a,x=anchor_mat('anchor1');y,x2=anchor_mat('rest1')
    need(np.isnan(a[:,2:,2:]).all()and np.max(abs(x-x2))<.0002,'withheld')
    pred=np.load(D/'anchorPred.npz');target=y[48:,2:,2:]
    need(np.max(abs(pred['low']-estimate(a,2,p['ridge'],1)))<1e-8,'formula')
    for metric,fn in [('total',lambda u:u),('inter',dc)]:
        err={k:np.mean(fn(pred[k][48:]-target)**2)for k in pred}
        val=1-err['low']/min(err[k]for k in ['add','zero','copy','col','form'])
        need(abs(val-r('anchorResults')['held2']['methods']['low'][metric]['vsBest'][0])<1e-8,'anchor')
    rows=tables('old')[0];j=next(i for i,v in enumerate(u)if v['ids'][0]=='SAEL6')
    html=(D/'sage-grid.html').read_text(encoding='utf-8')
    extract=lambda k:json.loads(html.split('const '+k+'=')[1].splitlines()[0])
    colors=extract('colors');scores=extract('scores');palette='黑蓝棕灰绿橙粉紫红白黄'
    for form in [0,1]:
        z=rows[2*j+form]
        need(colors[form]==[''.join(palette[k]for k in x)for x in z.argmax(-1)],'color chart')
        need(np.max(abs(np.array(scores[form])-(z[:,:,8]-z[:,:,7])))<=.00501,'margin chart')
    files=[*Path(__file__).parent.glob('p4592_*.py'),*[q for q in D.rglob('*')if q.is_file()and q.name!='final.json']]
    manifest={q.resolve().relative_to(ROOT).as_posix():sha(q)for q in sorted(files)}
    print('verified',stats0,len(files),sum(q.stat().st_size for q in files))
    if 'final' in sys.argv:
        if (D/'final.json').exists():need(r('final')['files']==manifest,'manifest')
        else:save(D/'final.json',dict(phase=4592,offline=True,official=False,time=clock(),stages=stages,statistics=stats0,files=manifest))
        print(sha(D/'final.json'))
if __name__=='__main__':audit()
