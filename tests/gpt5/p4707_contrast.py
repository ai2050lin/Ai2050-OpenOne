"""Paired, exploratory within-triad comparisons on the frozen endpoints."""
from p4707_score import *
def run(tag):
    f=R/tag[0];doc=read(R/f'{tag}.json')
    z=dict(np.load(f/'endpoints.npz'))
    cal=np.load(f/'cal.npy').argmax(1).reshape(32,3)
    idx={k:np.array([256+i for i,r in enumerate(doc['three'])if r['mode']==k])for k in ['near','exact','null']}
    rows=[doc['three'][i-256]for i in idx['near']]
    for k in idx:
        for i,r in zip(idx[k],rows):
            s=doc['three'][i-256]
            assert (s['slot'],s['order'],s['fam'])==(r['slot'],r['order'],r['fam'])
            assert s['ids'][:-11]==r['ids'][:-11]
    cols=np.array([cal[r['g'],r['order']] for r in rows])
    mask=cols.max(1)!=cols.min(1)
    slot=np.arange(288)%3
    def tally(y):
        own=y[np.arange(288),cols[np.arange(288),slot]]
        return total((1.5*own-.5*y[np.arange(288)[:,None],cols].sum(1))*mask)/total(mask)
    def score(l,m):
        i=idx[m]
        return dict(net=tally(z[l+'noise'][i]-z[l+'drop'][i]),swap=tally(z['base'][i]-z[l+'whole'][i]),
            rescue=tally(z[l+'rescue'][i]-z[l+'drop'][i]),reverse=tally(z[l+'twice'][i]-z[l+'flip'][i]))
    out={}
    for a,b,label in [(score('14','near'),score('14','exact'),'nearMinusExact'),(score('14','near'),score('8','near'),'lateMinusEarly')]:
        out[label]={k:ci(a[k]-b[k])for k in a}
        print(tag,label,np.round([out[label][k]for k in ['net','swap','rescue','reverse']],4).tolist())
    write(R/f'{tag}_contrast.json',out)
if __name__=='__main__':
    for tag in MODELS:run(tag)
