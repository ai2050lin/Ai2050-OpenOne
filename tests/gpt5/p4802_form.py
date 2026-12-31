"""Post-hoc robustness: use the actual first-token form rather than average over the five forms."""
from p4802_stats import *
def main():
    d=read(R/'test.json');b=out('base');gs=section(d,b)
    a=collections.defaultdict(dict);rows=[]
    for tag in ('trial','dose'):
        for x in out(tag):
            a[x['case']][x['arm']]=np.array(x['colors55']).reshape(11,5)
    for k in d['units'][:3]:
        u=str(k)
        for i,j in zip(gs['primaryColor'],gs['primaryName']):
            v=b[d['receivers'][i]['seq']]
            f=d['codes'][colors.index(v['word'])].index(v['tokens'][0])
            def response(c,plus,minus):
                e=(a[c][plus]-a[c][minus])[:,f]
                return e-e.mean()
            def cosine(x,y):return x@y/max(1e-12,np.linalg.norm(x)*np.linalg.norm(y))
            p,q=[response(c,'n'+u,'natural')for c in (i,j)]
            s,t=[response(c,'plus'+u,'minus'+u)for c in (i,j)]
            rows.append(dict(unit=k,colorCase=i,nameCase=j,form=f,ab=cosine(p,q),fixed=cosine(s,t)))
        print(k,[(sum(x[m]>0 for x in rows if x['unit']==k),np.median([x[m]for x in rows if x['unit']==k]))for m in ('ab','fixed')])
    table('actualForm',rows)
if __name__=='__main__':main()
