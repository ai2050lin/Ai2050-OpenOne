"""Secondary diagnostics. No fitted results count as a pre-intervention forecast."""
from p4717_score import *
def diagnose(tag):
    f=verify(tag);p=np.load(f/'forecast.npz');z=read(R/f'{tag}_score.json')
    out=[];maps={}
    for j in range(2):
        a=dict(np.load(f/f'frame{j}.npz'))
        cells=[]
        for u in range(3):
            g={k:response(a[k])[:,:,u] for k in ['full','half','wrong','noise','reverse','anchor','QK','V']}
            c=response(a['common'])[:,:,u,None]
            y=g['full'];delta=y-c
            sq0=sq(delta)
            I=dc(y);P=dc(p['pred'][3,j,:,:,u])
            maps[f'F{j}B{u}']=np.stack([I,P,dc(g['anchor']),dc(g['V']),dc(g['QK']),dc(g['half'])])
            # fraction of ablated energy along full response (gain-like), remainder is orthogonal
            scale=(delta*y).sum(-1,keepdims=True)/np.maximum((y*y).sum(-1,keepdims=True),1.e-15)
            interp=ci(sq(scale*y)/sq0)
            comp={}
            for k in ('V','QK','half','wrong','noise','reverse'):
                h=g[k]-c
                comp[k]=ci((sq(h)+sq0-sq(delta-h))/(2*sq0))
            # fitted post hoc upper bound on the benefit of uniform output rescaling
            val=z['cells'][j][u]['pred']
            # cross-label position of the actual source residual vs frozen predictors
            sample={k:dict(whiteBlack=float(h[0,0,0,9]-h[0,0,0,0]),size=float(np.linalg.norm(h[0,0,0])))for k,h in g.items()}
            cells.append(dict(projection=comp,gainLike=interp,scaleUpper=max(0,val['cos'])**2,
                interactionVsMain=ci(energy(y)/sq0),sample=sample,
                commonShift=ci(1-energy(y-g['anchor'])/energy(y)),
                receiverSpread=ci(sq(delta-delta.mean(2,keepdims=True))/sq0)))
        out.append(cells)
    np.savez(R/f'{tag}_maps.npz',**maps)
    write(R/f'{tag}_diagnostics.json',out)
    print(tag,'I residual share',out[1][2]['interactionVsMain'],'gain-like',out[1][2]['gainLike'])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:] or MODELS:diagnose(tag)
