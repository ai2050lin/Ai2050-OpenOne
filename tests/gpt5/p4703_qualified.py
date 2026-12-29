"""Exploratory consistency check: no filtering in main analysis."""
from p4703_score import *
def calc(tag):
    a=dict(np.load(R/tag[0]/'arms.npz'))
    rows=read(R/f'{tag}.json')['rows']
    on=np.array([r['chosen']for r in rows[::2]])
    c=winner(np.load(prev02/tag[0]/'arms.npz')['cal'][96:]).reshape(N,3)
    x=winner(a['base'][::2]);t=winner(a['base'][1::2])
    g=np.arange(1024)//32
    ix=np.flatnonzero(on&(x==c[g,0])&(t==c[g,1])&(t!=x))
    z={}
    for k in ['direct','indirect','joint','wrongJoint','naturalPair']:
        z[k]=int((winner(a[k])[ix]==t[ix]).sum())
    y=dict(n=len(ix),groups=len(np.unique(g[ix])),hits=z)
    print(tag,y)
    write(R/f'{tag}_qualified.json',y)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:calc(tag)
