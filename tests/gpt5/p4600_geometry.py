"""Freeze reference predictors before scoring and compare to within-target baselines."""
from p4600_score import *
def predict(tag):
    dr=D/tag/'local';rows=jsonread(D/'panel.json')['panel'];res={}
    for l in [0,8]:
        f=dr/f'hs{l}.npy'
        h=np.load(f,mmap_mode='r')
        idx=0;risks=[];matches=[]
        for v in rows:
            a=v['target']['token'];n=len(a)
            for j in range(2):
                for u in v['refs']:
                    b=u['token'];need(len(b)==n,'length')
                    x,y=h[idx:idx+2*(n+7)].astype(float).reshape(2,n+7,-1)[:,:n];idx+=2*(n+7)
                    risk=np.sqrt(1+np.mean((x-y)**2,1)/np.mean((x+y)**2,1))-1
                    risks.append(float(risk.mean()))
                    matches.append(float(np.mean(np.array(a)==b)))
        need(idx==len(h),'end')
        res[str(l)]=dict(sha=sha(f),risk=risks,match=matches)
    return res
def freeze(tag):
    p=D/'geometry_seal.json';need(not p.exists(),'exists')
    a=predict(tag)
    save(p,dict(inputs=a,protocol=sha(D/'geometry.md'),code=sha(Path(__file__)),time=clock()))
def measure(dr,rows,Y,A):
    g=Family(np.array([u['target']['family']for u in rows]))
    Y=Y-Y.mean(-1,keepdims=True)
    E=dict(zip(labels60,((Y-Y[:1])**2).mean(-1)))
    out={}
    for s in ['0','8']:
        k='s'+s+'m';u=E[k+'31'];d=E[k+'30']-u
        r=np.array(A[s]['risk']).reshape(u.shape)
        m=np.array(A[s]['match']).reshape(u.shape)
        den=E['base'+s].mean((1,2))
        def best(x,key):
            h=key==key.min(-1,keepdims=True)
            return ((h*x).sum(-1)/h.sum(-1)).mean(-1)
        e=u.mean((1,2));base=best(u,r);m0=best(u,-m)
        y=Y[labels60.index(k+'31')].mean(2,keepdims=True)
        ens=((y-Y[0])**2).mean((1,2,3))
        out[s]=dict(contrast=ratio(g,best(d,-r)-best(d,r),den),near=ratio(g,e-base,den),
            overlap=ratio(g,e-m0,den),relative=ratio(g,m0-base,den),ensemble=ratio(g,e-ens,den),
            allOverlapTied=int((m.min(-1)==m.max(-1)).sum()))
    return out
def result(tag):
    dr=valid(tag);rows=jsonread(D/'panel.json')['panel']
    p=jsonread(D/'geometry_seal.json')
    check(D/'geometry.md',p['protocol']);check(Path(__file__),p['code'])
    need(p['inputs']==predict(tag),'ref choices')
    out=measure(dr,rows,readscores(dr,rows),p['inputs'])
    save(D/'geometry.json',out);print(out)
if __name__=='__main__':
    (freeze if sys.argv[-1]=='freeze'else result)(sys.argv[1])
