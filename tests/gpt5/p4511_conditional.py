"""Part-conditional transport on new family folds of an exposed grid."""
from p4511_map import *
PART=BASE11/'conditional'
RULEP=dict(goal='Post hoc after donor vs recipient part split. Predict unseen off-diagonal responses from the matched diagonal only. No fitting on test family, cross-part outputs or profile. Secondary trained with cross-part outputs on training families for diagnosis.',
    design='Each donor x is the natural 256D B-A difference from one part and name. Learn separate linear maps per recipient part using matching donor/recipient organ on other-family card only. Average the four recipient targets for fitting. For held prompts use actual part (token baseline), or estimate part from original pre-B28 end via other-family card centroids, with no test labels. Interpolate maps. Compare to one unconditional map, donor-part map and role reversal. Compare low-level part on hs19 vs hs27. Never tune.',
    target='Off-diagonal B-A terminal effect, no held outputs at prediction. Also predict fruit minus flower holding identical donor signal fixed. Unit-level changes secondary. Conditional transfer requires ten R>.10 on both, advantage>=.05 and paired family 95% lower>0 vs unconditional and donor part on each in all panels for primary hs27, 2 frames x 2 precisions x 2 donor organs x 2 name types. Oracle token baseline and model fit on all training cells separately labeled. 4000 family draws. Not a new blind test.')
def arrays11():
    units=np.load(D11/'units.npz')
    Y={}
    for mode,a in data07(D11):
        v=np.concatenate([a['ten'],units[mode].astype(float)],2)
        d=dict(tensors(v))
        # Paired recipient axes [flower, fruit] at fixed donor organ and donor name.
        z=np.empty((2,85,2,2,2,2,2,14))
        for r in range(2):
            for p in range(2):
                z[:,:,p,:,:, :,r]=d['both' if r==p else 'otherPart'][:,:,r]
        Y[mode]=z.transpose(0,1,2,5,6,3,4,7).reshape(680,2,4,14)
    return Y
def predict11(q,Y,log):
    x=data_map(q)['pair'];f=fam(q)
    group=np.tile(f.repeat(4),2);i=np.arange(680);organ=(i%4)//2
    z={l:f64(load_trace(l)['end']).astype(float).reshape(2,85,2,4,-1) for l in [19,27]}
    gates={l:np.empty((2,85,2,4)) for l in z}
    hat={k:np.empty((680,2,4,14)) for k in ['shared','donor','token','reverse','hs19','hs27','crossFit']}
    target=Y['native'].mean(2)
    K=x@x.T
    for j,h in enumerate(np.unique(f)):
        test=i[group==h];train=i[(group!=h)&(i<340)]
        def fit(a,b):
            G=K[np.ix_(a,a)];lam=.25*G.trace()/len(a)
            return K[np.ix_(test,a)]@np.linalg.solve(G+lam*np.eye(len(a)),b)
        shared=fit(train,target[train,organ[train]])
        hat['shared'][test]=shared[:,None,None]
        mat=[]
        for part in (0,1):
            indices=train[organ[train]==part]
            mat.append(fit(indices,target[indices,part]))
        mat=np.stack(mat,1)
        hat['token'][test]=mat[:,:,None]
        hat['reverse'][test]=mat[:,::-1,None]
        hat['donor'][test]=mat[np.arange(len(test)),organ[test]][:,None,None]
        hat['crossFit'][test]=fit(train,target[train].reshape(len(train),-1)).reshape(len(test),2,1,14)
        for l,act in z.items():
            base=act[0,f!=h].mean((0,2))
            v=base[1]-base[0]
            gate=(act[:,f==h]-base[0])@v/(v@v)
            gates[l][:,f==h]=gate
            # Explicit index by actual recipient. No organ averaging at test time.
            w=gate.reshape(-1,2,4).repeat(4,axis=0)[:,:,:,None]
            hat['hs'+str(l)][test]=mat[:,0,None,None,:]+w*(mat[:,1,None,None,:]-mat[:,0,None,None,:])
        if j%12==0:log('fit '+str(j),j+1,46)
    eq(hat['shared'][:,:,:,:10],np.broadcast_to(np.load(MD/'forecast.npz')['pair'][:,None,None,:10],(680,2,4,10)))
    return hat,gates
def run_p(q,log):
    need(read(MD/'index.json')['files']==src.inventory(MD),'map')
    Y=arrays11()
    ref=outputs()
    for k,a in Y.items():
        eq(a[np.arange(680),np.arange(680)%4//2],ref[k][:,:,:14])
    guesses,gates=predict11(q,Y,log)
    diag={};cases=[];tab=[];f=fam(q)
    for l,u in gates.items():
        for j,fr in enumerate(FRAMES):
            truth=np.arange(2)[None,:,None]
            diag[fr+str(l)]=dict(accuracy=float(np.mean((u[j]>.5)==truth)),rms=float(np.sqrt(((u[j]-truth)**2).mean())),
                flower=float(u[j,:,0].mean()),fruit=float(u[j,:,1].mean()))
    result={}
    for mode,y in Y.items():
        for j,fr in enumerate(FRAMES):
            for p,part in enumerate(('flower','fruit')):
                for r,reg in enumerate(('taxon','common')):
                    i=340*j+4*np.arange(85)+p*2+r
                    for contrast in ['opposite','change']:
                        for space,c in [('ten',slice(10)),('trio',slice(10,13)),('white',slice(13,14))]:
                            def view(v):
                                a=v[i,:,:,c]
                                return a[:,1-p] if contrast=='opposite' else a[:,1]-a[:,0]
                            t=view(y);den=norm(t)
                            err={k:norm(t-view(x)) for k,x in guesses.items()}
                            label='_'.join([mode,fr,part,reg,contrast,space]);s=result[label]={}
                            for k,e in err.items():
                                R=ratio(den-e,den,f)
                                eq(score0(t,view(guesses[k])),R[0])
                                g={w:ratio(err[w]-e,den,f) for w in ['shared','donor','token']}
                                ok=R[0]>.10 and all(g[w][0]>=.05 and g[w][1]>0 for w in ('shared','donor'))
                                s[k]=dict(R=R,gains=g,passed=bool(ok))
                                tab.append(dict(panel=label,method=k,R=R[0],lo=R[1],hi=R[2],gain=g['shared'][0],
                                    gainLow=g['shared'][1],vsDonor=g['donor'][0],vsToken=g['token'][0],passed=bool(ok)))
                            if space=='ten':
                                for b0 in range(85):cases.append(dict(case=label+'_'+str(b0),family=f[b0],den=den[b0],**{k:v[b0] for k,v in err.items()}))
    path=PART/'local'/'forecast.npz'
    arrays=dict(**guesses,gate19=gates[19],gate27=gates[27])
    if not path.exists():np.savez(path,**arrays)
    with np.load(path) as Z:
        for k,x in arrays.items():eq(Z[k],x)
    log('complete',46,46)
    return dict(panels=result,part=diag,reference=file_sha(MD/'index.json')),cases,tab
if __name__=='__main__':stage11(PART,run_p,RULEP)
