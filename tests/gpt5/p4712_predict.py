"""Sealable early-state operators, same ridge and trace budgets, no test endpoints."""
from p4712_panel import *
from p4709_predict import lock
import torch as t
def maps(x,k):
    x=x[:FIT+N,-50:]
    def unit(v):return t.nn.functional.normalize(v,dim=-1)
    def gram(v):
        u=unit(v).transpose(0,1)
        return (u[:,:FIT]@u.transpose(1,2)).mean(0)
    # No target annotation. Use only fixed text slots and opposite-group minimal pairs.
    ix=t.arange(len(x),device=x.device)
    match=(unit(x[:,39:40])*unit(x[:,[4,15,26]])).sum(-1)
    elig=(unit(x[:,35:36])*unit(x[:,[1,12,23]])).sum(-1)
    labels=t.cat([match,elig,match*elig],1)
    lm=unit(labels);m=lm[:FIT]@lm.T
    shape=gram(x[:,[1,4,12,15,23,26,35,39]])
    names=gram(x[:,[8,9,19,20,30,31]])
    end=gram(x[:,39:])
    delta=gram(x[:,39:]-x[ix^8,39:])
    lex=(m+names+shape+m*names)/4
    joint=(lex+end+delta+delta*m+end*names)/5
    return {label+str(k):a.cpu().numpy() for label,a in [('early',joint),('lex',lex)]}
def weights(h):
    a=h[:,:FIT].astype(float)+.05*np.eye(FIT)
    z=np.ones((FIT+1,FIT+1));z[0,0]=0;z[1:,1:]=a
    return np.linalg.solve(z,np.vstack([np.ones(N),h[:,FIT:]]))[1:].T
def seal_predict(kernels,truth,f):
    weights_all={k:weights(h) for k,h in kernels.items()}
    ii=np.arange(FIT+N);rows=ii%32
    weights_all['cell']=(rows[FIT:,None]==rows[None,:FIT])/TRAIN
    weights_all['mean']=np.full((N,FIT),1/FIT)
    op=np.vstack(list(weights_all.values()))
    np.savez(f/'maps.npz',**kernels)
    np.savez(f/'train.npz',**truth)
    # Single-precision output, double precision linear solve.
    w=t.as_tensor(op,dtype=t.float32,device='cuda')
    outs={}
    for name,y in truth.items():
        flat=t.as_tensor(y,device='cuda',dtype=t.float32).reshape(FIT,-1)
        pred=(w@flat).reshape(len(weights_all),N,*y.shape[1:]).cpu().numpy()
        outs[name]=pred
    write(f/'labels.json',list(weights_all))
    lock(f,'sealed',outs,[f/'maps.npz',f/'train.npz',f/'labels.json'])
