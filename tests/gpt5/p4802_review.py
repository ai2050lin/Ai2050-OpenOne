"""Descriptive checks for rank dependence, first token vs final answer and context."""
from p4802_stats import *
def report():
    d=read(R/'test.json');v=out('trial');b=out('base');gs=section(d,b);a=collections.defaultdict(dict)
    for j,x in enumerate(v):a[x['case']][x['arm']]=j
    tr=np.load(R/'trial/trace.npz');u=tr['unit']
    scores=lambda x:np.array(x['colors55']).reshape(11,5)
    def change(i,k):
        nat=v[a[i]['natural']];x=v[a[i][k]];delta=scores(x)-scores(nat)
        return (delta.mean(1)-delta.mean())*1.1
    rows=[];dam=[];spot=[]
    for c,i in zip(gs['primaryColor'],gs['primaryName']):
        for k in ['n9562','n12412','n1409','trio','shared','all','ctrlAll','both']:
            x=change(c,k);y=change(i,k)
            p=v[a[c]['natural']];q=v[a[i]['natural']]
            rows.append(dict(colorCase=c,nameCase=i,token=p['tokens'][0],decoded=p['lead'],arm=k,cosine=float((x@y)/max(1e-12,np.linalg.norm(x)*np.linalg.norm(y))),normA=np.linalg.norm(x),normB=np.linalg.norm(y),firstA=v[a[c][k]]['lead'],firstB=v[a[i][k]]['lead'],word=b[p['seq']]['word'],fact=b[q['seq']]['label']))
    for key in ['newColor','name','primaryColor','primaryName','category','reuse','color']:
        for k in ['n9562','n12412','n1409','trio','shared','all','ctrlAll','both','rescueU','rescueG','rescueZ','replay','same','cross','wrong','otherForm']:
            xx=[v[a[i][k]]for i in gs[key]if k in a[i]]
            if not xx:continue
            fail=[x for x in xx if not correct(x,b[x['seq']]['label'])]
            bad=0;contains=0
            for x in fail:
                w=b[x['seq']]['label'];col,_,status=parse(x['text'],x['stop'])
                if status=='single'and col!=[w]and key not in ['name','primaryName','category']:bad+=1
                if re.search(r'\b'+re.escape(w)+r'\b',x['text'],re.I):contains+=1
            spot.append(dict(panel=key,arm=k,n=len(xx),lost=len(fail),otherSingleColor=bad,contains=contains,limit=sum(x['stop']=='limit'for x in fail),changedButHeld=sum(x['tokens'][0]!=x['target']and correct(x,b[x['seq']]['label'])for x in xx)))
            for x in fail:dam.append(dict(panel=key,arm=k,case=x['case'],label=b[x['seq']]['label'],prompt=b[x['seq']]['prompt'],answer=x['text'],stop=x['stop']))
    table('sameToken',rows);table('failures',dam);table('review',spot)
if __name__=='__main__':report()
