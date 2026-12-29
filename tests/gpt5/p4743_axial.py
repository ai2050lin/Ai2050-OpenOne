"""Diagnostic only. Does scaling of observed free response reproduce the Gate clamp contrast?"""
from p4743_score import *
def run(tag):
    doc,L,e,out=dataset(tag)
    m,_,_=masks(tag,doc,L,out)
    base=L['free_omit'];a=L['free_own']-base
    parts={};out={}
    for key in ['alias','third','own']:
        b=L['free_'+key]-base
        g=L['g_'+key]-base
        ratio=dot(g,b)/np.maximum(dot(b,b),1e-14)
        approx=b*ratio[:,None]
        axial=mse(a-approx)-mse(a-b)
        orthogonal=mse(a-g)-mse(a-approx)
        assert abs(dot(g-approx,approx)).max()<1e-7
        assert abs(axial+orthogonal-(mse(a-g)-mse(a-b))).max()<1e-10
        parts[key]=dict(axial=axial,orthogonal=orthogonal,ratio=ratio,perpEnergy=mse(g-approx),energy=mse(g))
    # Cross-group scalar null. Other folds' OWN replay only, no alternate-name donors.
    fold=np.arange(len(a))//16%4
    scales=np.array([np.median(parts['own']['ratio'][fold!=f]) for f in range(4)])
    approx={}
    for key in ['alias','third']:
        b=L['free_'+key]-base
        approx[key]=mse(a-scales[fold,None]*b)-mse(a-b)
    out['foldScales']=scales.tolist()
    expected=approx['alias']-approx['third']
    realized=sum(parts['alias'][key]-parts['third'][key] for key in ['axial','orthogonal'])
    out['residual']=boot(realized-expected)
    for k in ['all','daily','plant','ownGroup','plantGenus']:
        sel=m[k]
        if not sel.any():continue
        den=mse(a[sel]).mean()
        v={}
        for u,w in parts.items():
            v[u]=dict(axial=w['axial'][sel].mean()/den,orthogonal=w['orthogonal'][sel].mean()/den,
                 ratio=np.median(w['ratio'][sel]),fraction=w['perpEnergy'][sel].sum()/w['energy'][sel].sum())
        v['contrast']={k:v['alias'][k]-v['third'][k]for k in ['axial','orthogonal']}
        v['contrast'].update(scalar=expected[sel].mean()/den,actual=realized[sel].mean()/den,
            residual=(realized-expected)[sel].mean()/den,rmse=np.sqrt(np.mean((realized-expected)[sel]**2)))
        out[k]=v
    for k in ['axial','orthogonal']:out[k]=boot(parts['alias'][k]-parts['third'][k])
    write(R/f'{tag}_axial.json',out)
    print(tag,out['all'],out['orthogonal'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run(tag)
