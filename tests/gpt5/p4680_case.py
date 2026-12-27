"""Reproducible examples, first off-diagonal and lexical controls."""
from p4680_metrics import *
def example(tag):
    path=B/tag[0]
    rows=read(B/f'{tag}_test.json')['rows']
    a=np.load(path/'arms.npz')
    site=np.load(path/'site.npz')
    p=np.load(path/'forecast20.npz')['joint']
    d=np.load(U/(tag[0]+'t')/'operations.npz')['direct']
    result={}
    for i in (4,5,8,12,16):
        r=rows[i]
        s,t=(r['inside'],r['outer']) if r['inner'] else (r['outer'],r['inside'])
        outputs={}
        for k in ('base','A','R','joint','noise','ut','uc','sc','order','plus','pluscut','pluscontrol','jointcut'):
            v=a[k][i]
            competitor=max((j for j in range(11) if j!=t),key=v.__getitem__)
            third=max((j for j in range(11) if j not in (s,t)),key=v.__getitem__)
            outputs[k]=[colors[v.argmax()],float(v[s]),float(v[t]),colors[competitor],float(v[competitor]),
                        float(v[t]-v[competitor]),colors[third]]
        v=p[i,33:44]
        outputs['forecast']=[colors[v.argmax()],float(v[t]-np.delete(v,t).max()),colors[max((j for j in range(11) if j not in (s,t)),key=v.__getitem__)]]
        donors=site['donors'][i]
        result[str(i)]=dict(text=r['text'],start=r['start'],end=r['end'],slot=r['slot'],last=len(r['ids'])-1,
            alpha=float(site['alpha'][i]),A=float(abs(site['alpha'][i])*np.linalg.norm(d)),R=float(site['length'][i]),
            donors=donors.tolist(),texts=[rows[j]['text'] for j in donors],output=outputs)
    write(B/f'{tag}_examples.json',result)
if __name__=='__main__':
    for tag in sys.argv[1:] or models:example(tag)
