"""A downstream diagnostic. Mean white-token logit contrasts are not model interventions."""
import p4524_base
from p4530_account import *
L30=R30/'late'
def late30(q,log):
    from safetensors import safe_open
    M=panel28(M30);src=M['origin'][M['used']]
    data,_=blocks30(34);Z=B17(data['z']).astype(float);G=B17(data['gate']).astype(float);U=B17(data['up']).astype(float)
    root=grid.parent.MDL;key='model.layers.34.mlp.down_proj.weight'
    index=read(root/'model.safetensors.index.json')['weight_map'];name=index[key]
    need(file_sha(root/name)==q['snapshot']['hashes'][name],'weight')
    with safe_open(root/name,framework='pt',device='cpu')as h:W=h.get_tensor(key)[:,NEURONS30].double().numpy()
    files15(D17,['readout.npy','b34.npz','header.json'])
    projection=np.load(D17/'readout.npy').astype(float)@W
    prev=np.load(D17/'b34.npz')['down'][:,NEURONS30]
    err=float(abs(projection-prev).max());need(err<1.e-4,'column')
    cuts=np.cumsum([0]+list(map(len,q['design']['choices'])))
    vals=np.stack([projection[i:j].mean(0)for i,j in zip(cuts,cuts[1:])])
    white=inv.HUES.index('white');col=vals[white]-np.delete(vals,white,axis=0).mean(0)
    log('columns',1,3)
    before=B17(fetch30(src,34,3)).astype(float);after=B17(fetch30(src,35,3)).astype(float)
    end=B17(fetch30(src,40,3)).astype(float)
    invrms=1/np.sqrt((end**2).mean(1)+read(D17/'header.json')['eps'])
    answer=panel28(S29)['answer34_W'];weight=answer@W
    final=Z*invrms[:,None]*col
    scale=.5*(1/np.linalg.norm(before,axis=1)+1/np.linalg.norm(after,axis=1))
    log('terminal',2,3);cases=[];rows=[];record={}
    gate=G/(1+np.exp(-G));E=Z-gate*U
    for flip in (0,1):
        owner,p,t=indices30(M,flip)
        V=weight[owner]*(Z[p]*scale[p,None]-Z[t]*scale[t,None])
        actual=(answer[owner]*(unit23(after[p])-unit23(before[p])-unit23(after[t])+unit23(before[t]))).sum(1)
        delta=final[p]-final[t]
        record['id'+str(flip)]=V;record['white'+str(flip)]=delta
        g=(gate[p]-gate[t])*.5*(U[p]+U[t])
        u=(U[p]-U[t])*.5*(gate[p]+gate[t])
        need(abs(g+u+E[p]-E[t]-Z[p]+Z[t]).max()<1.e-9,'product')
        for k,s in enumerate(readcsv16(M30)):
            cases.append(dict(code=s['code'],rival=s['rival'],pool=s['pool'],flip=flip,dominated=s['dominated'],
                zPos=Z[p[k],0],zOther=Z[t[k],0],gateChange=g[k,0],upChange=u[k,0],rounding=E[p[k],0]-E[t[k],0],
                id9998=V[k,0],idAll=actual[k],white9998=delta[k,0]))
        for pool,mask in masks30(M).items():
            for subset,idx in [('dominated',mask&M['dominated']),('other',mask&~M['dominated'])]:
                for j,k in enumerate(NEURONS30):
                    rows.append(dict(pool=pool,group=subset,flip=flip,unit=k,n=int(idx.sum()),colWhite=col[j],
                       gateAbs=float(abs(g[idx,j]).mean()),upAbs=float(abs(u[idx,j]).mean()),roundingAbs=float(abs(E[p[idx],j]-E[t[idx],j]).mean()),
                       zAbs=float(abs(Z[p[idx],j]-Z[t[idx],j]).mean()),whiteDelta=float(delta[idx,j].mean()),whiteAbs=float(abs(delta[idx,j]).mean()),
                       idDelta=float(V[idx,j].mean()),idAbs=float(abs(V[idx,j]).mean()),allAbs=float(abs(actual[idx]).mean())))
    archive20(L30,**record,Z=Z,G=G,U=U,head=projection,white=col,W=W)
    log('check',3,3)
    return dict(projectionError=err,units=NEURONS30,hues=list(inv.HUES),limit='B34 follows hs34. z split via SiLU in float64, record BF16 remainder. White projection uses actual final RMS and equally weighted group means of selected token logits, excluding downstream compensation and nonlinear pooling. Identity term uses direct column at average inverse input/output length; no causal effect or class correctness.'),cases,rows
if __name__=='__main__':
    stage30(L30,late30,'Use pre-existing B34 9998/7339 and controls 8362/15391 after the response. Actual gate, up and product differences, direct final white-minus-others mean token logit contrast using observed final RMS, and direct projection to the external readout. Do not attribute upstream effect.',[M30,C30,A30],['p4530_native.py','p4530_account.py'])
