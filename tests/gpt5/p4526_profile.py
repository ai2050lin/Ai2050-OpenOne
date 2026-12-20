"""P4526. Orthogonal 2x2 decomposition in responses and controls with matched within-genus permutations."""
import p4524_base
from p4526_base import *

def factorial26(Z):
    # Z: pair, scientific/alternate, NP/PN, hue
    s,t,u,v=Z[:,0,0],Z[:,0,1],Z[:,1,0],Z[:,1,1]
    M=np.stack([s+t+u+v,s+t-u-v,s-t+u-v,s-t-u+v],1)/4
    E=(M*M).mean(2)
    need(np.max(abs(E.sum(1)-(Z*Z).mean((1,2,3))))<1.e-9,'Parseval')
    return E

def profile26(q,log):
    m,fields,z,y,f,sub=data26(q)
    table=[];cases=[];pan={};details={}
    for num,(label,idx)in enumerate(sub.items()):
        pairs=pairing21(m,idx)
        if not len(pairs):continue
        a,b=pairs.T;delta=z[a]-z[b]
        E=factorial26(delta);aggregate,counts=draws26(m,pairs)
        same=(delta[:,:,0]*delta[:,:,1]).mean((1,2))
        crossed=(delta[:,0]*delta[:,1,::-1]).mean((1,2))
        equal=(delta[:,0]*delta[:,1]).mean((1,2))
        need(np.max(abs(crossed-E@[1,-1,-1,1]))<1.e-9,'cross identity')
        raw=aggregate(np.column_stack([E,same,crossed,equal]))
        den=raw[:,:4].sum(1);v=raw/den[:,None]
        row=dict(scope=label,subjects=len(idx),**counts,approxMDE=2.802/np.sqrt(counts['families']))
        for k,key in enumerate(['mean','name','order','interaction','sameName','bothSwitch','nameSwitch']):ci21(row,key,v[:,k])
        # Alternate-name block including both orders is reassigned inside each genus.
        perm=np.zeros(4097);rng=np.random.default_rng(4526);energy=0;individual=0;N=0
        for (family,genus),g in bygen17(m,idx):
            if len(g)<2:continue
            n=len(g);X=z[g];R=X-X.mean(0)
            S=R[:,0].reshape(n,-1);T=R[:,1,::-1].reshape(n,-1)
            dot=S@T.T
            ii=np.arange(n);order=np.vstack([ii,rng.random((4096,n)).argsort(1)])
            perm+=2*dot[ii,order].sum(1)/((n-1)*T.shape[1])
            energy+=(X*X).mean();individual+=(R*R).mean();N+=1
            if label=='held':
                cases.append(dict(family=family,genus=genus,n=n,within=float((R*R).mean()),total=float((X*X).mean()),
                   same=float((R[:,:,0]*R[:,:,1]).mean()),cross=float((R[:,0]*R[:,1,::-1]).mean())))
        perm/=N*den[0]
        need(abs(perm[0]-row['bothSwitch'])<1.e-10,'paired product')
        row.update(p=float((perm>=perm[0]-1.e-12).mean()),null=float(perm[1:].mean()),withinEnergy=float(individual/energy),used=sum(v['n']for v in cases)if label=='held'else sum(len(g)for _,g in bygen17(m,idx)if len(g)>1))
        pan[label+'_pairs']=pairs;pan[label+'_perms']=perm;pan[label+'_energy']=E
        table.append(row)
        details[label]=dict(coherent=bool(counts['genera']>=20 and counts['families']>=10 and row['bothSwitch']>.1 and row['bothSwitchLo']>0 and row['p']<.025))
        log(label,num+1,len(sub))
    archive20(P26,**pan,train=sub['development'],test=sub['held'])
    return dict(groups=details,limit='Mean across four cells contains noise and cannot be called shared storage. Both-switch product is sign-sensitive, normalized by average energy. WithinEnergy uses equal-genus species means, not mean pair energy. Pairing input for evaluation only. Homogeneous name-type subgroups are separate.'),cases,table
if __name__=='__main__':
    stage26(P26,profile26,'Four balanced score views at fixed suffix. Use numerator of each pairwise scalar product divided by mean pair energy, equal genera. Decompose within-genus differences by the four orthogonal +/- contrasts. Shuffle alternate names as intact two-order blocks within each included genus. Require bothSwitch>.1 with family lower>0 and one-sided p<.025. Clean is both names token-disjoint within species and alternatives both common names. All data previously exposed.')
