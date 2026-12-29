"""Exploratory split of the measured parallel term. No claim of upstream causation."""
from p4744_score import *
for tag in MODELS:
    d=R/tag;L=loadmat(d);a=L['free_own']-L['free_omit'];m=np.load(d/'match.npz')
    rows=[];output={}
    for arm,j in [('full',0),('matched',-1)]:
        z=center(m['logits'][j].astype(float))
        B,G=z[:,1:]-z[:,:1]
        lam=dot(B,G)/dot(B,B)
        # Same receiver scalar for both alias & third, excludes the two compared directions.
        c=lam[[0,3,4]].mean(0)
        shared=c[None,:,None]*B
        individual=(lam-c)[:,:,None]*B
        r=G-lam[:,:,None]*B
        # Shapley of quadratic error recovery: each component v contributes v.(2a-G)/5.
        terms=dot(np.stack([shared,individual,r]),2*a-G)/5
        assert np.max(abs(terms.sum(0)-(mse(a)-mse(G-a))))<1e-9
        if j<0:assert np.max(abs(terms[2]-np.load(d/'matrix.npz')['components'][1]))<.001
        rows.append(terms)
        gap=terms[:,1]-terms[:,2]
        output[arm]=dict(scalar=c.mean(),absResidual=np.abs(lam[1]-c).mean(),advantages=(gap.mean(1)/mse(a).mean()).tolist(),
                         absAdvantages=(abs(gap).mean(1)/mse(a).mean()).tolist(),intervals=(resample(gap.T)/mse(a).mean()).tolist())
    write(R/f'{tag}_components.json',output)
    np.savez(d/'components.npz',recovery=np.stack(rows))
    print(tag,output['matched'])
