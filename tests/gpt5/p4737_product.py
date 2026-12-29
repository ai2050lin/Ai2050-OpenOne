"""Exploratory exact four-cell product identity, signed projection onto local interaction."""
from p4737_forecast import *
def analyze(tag):
    d=R/tag;u=np.load(d/'map.npz');j=read(d/'meta.json')['unit']
    raw=u['g'].astype(float)
    a=raw[:,:,j];g=a/(1+np.exp(-a));v=raw[:,:,3+j]
    def fx(z):
        h,p,r,b=z
        return z.mean(0),(p-h+b-r)/2,(r-h+b-p)/2,b-p-r+h
    table={}
    for label,idx in [('real',[1,2,3,4]),('scaled',[1,2,5,6]),('previous',[1,12,13,15])]:
        if label=='previous':
            u=np.load(old36/tag/'map.npz');raw=u['gu'].astype(float)
            a=raw[:,:,j];g=a/(1+np.exp(-a));v=raw[:,:,3+j]
        N=960 if label=='previous' else 576
        m,p,r,i=fx(g[idx,:N]);n,q,s,joint=fx(v[idx,:N]);Y=fx((g*v)[idx,:N])[3]
        components=np.stack([m*joint,n*i,p*s,r*q])
        err=float(abs(components.sum(0)-Y).max());assert err<1e-9
        native=fx(u['z'][idx,:N,j].astype(float))[3]
        delta=float(abs(Y-native).max());assert delta<.01
        proj=components@Y/(Y@Y)
        cross=(g[idx[2],:N]-g[1,:N])*(v[idx[1],:N]-v[1,:N])
        paired=np.arange(N).reshape(-1,3 if N==960 else 2)
        perm=np.roll(paired,-1,axis=0).flatten()
        swapped=(g[idx[2],:N]-g[1,:N])[perm]*(v[idx[1],:N]-v[1,:N])
        def gain(x):return float(1-np.sum((x-native)**2)/(native@native))
        table[label]=dict(order=['meanGate x Iup','meanUp x Igate','GateP x UpR','GateR x UpP'],proj=proj.tolist(),maxIdentity=err,maxNative=delta,
                    rms=float(np.sqrt(np.mean(Y**2))),nativeRMS=float(np.sqrt(np.mean(native**2))),product=float(proj[2:].sum()),
                    align=float(1-np.sum((Y-components[3])**2)/(Y@Y)),three=gain(cross),wrong=gain(swapped),
                    local_energy=float(Y@Y/(fx((g*v)[idx,:N])[1]**2+fx((g*v)[idx,:N])[2]**2).sum()))
        np.savez(R/f'{tag}_{label}_components.npz',Y=Y,components=components,native=native,cross=cross,wrong=swapped)
        print(tag,label,proj.round(4),err,delta,table[label]['rms'])
    write(R/f'{tag}_product.json',table)
if __name__=='__main__':
    for tag in MODELS:analyze(tag)
