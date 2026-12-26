"""Post-hoc cross-model indexed matching for the graph-derived functional states."""
from p4648_base import *

def alignment():
    check_write(X,1<<24)
    doc=read(X/'panel.json')
    members=[g['vertices'] for g in doc['groups']]
    f=np.array([doc['rows'][group[0]]['family'] for group in members])
    p1,p2=[np.load(valid48(tag)/'pred.npz') for tag in ['qwen','glm']]
    tests={}
    for label,left,right in [('crossModelD',p1['zd'],p2['zd']),
                             ('crossModelE',p1['ze'],p2['ze']),
                             ('crossPromptQwen',p1['zd'],p1['ze']),
                             ('crossPromptGLM',p2['zd'],p2['ze']),
                             ('randomControlD',p1['sign'],p2['sign'])]:
        stats=[]
        for nodes in members:
            x,y=left[nodes],right[nodes]
            sim=x@y.T/np.sqrt(sq(x)[:,None]*sq(y)[None,:]).clip(1e-30)
            n=len(nodes)
            match=np.trace(sim)/n
            other=(sim.sum()-np.trace(sim))/(n*(n-1))
            mutually=((sim.argmax(0)==np.arange(n))&(sim.argmax(1)==np.arange(n))).mean()
            rank=lambda z: ((np.linalg.svd(z,compute_uv=False))**2)
            effective=lambda z:(z.sum()**2)/(z@z)
            stats.append([match,other,match-other,mutually,
                          ((sim.argmax(1)==np.arange(n)).sum()+(sim.argmax(0)==np.arange(n)).sum())/(2*n),
                          1/n,effective(rank(x)),effective(rank(y))])
        arr=np.array(stats)
        tests[label]=dict(mean=cluster(f,arr).mean(0).tolist(),matchedAdvantage=ci34(f,arr[:,2]))
    write(X/'align.json',tests)
    print(tests)
if __name__=='__main__':
    alignment()

