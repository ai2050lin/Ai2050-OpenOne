"""Exploratory decomposition of K_AB using saved gradient factors. No new forward pass."""
from p4585_measure import *
def spans():
    m=jsonread(MAT);sel=m['selected'];W=m['width']
    checkgrad()
    kr=np.load(GR/'kernel.npz')
    summary={}
    loc=np.arange(W)
    role=[]
    for i in sel:
        for k in [0,6]:
            z=m['rows'][12*i+k]
            role.append([loc<z['start'],(loc>=z['start'])&(loc<z['end']),loc>=z['end']])
    mask=np.array(role).astype(float)
    for name in ['B0O','B13D','B19D']:
        a,dd=[x.numpy().astype('f8')for x in t.load(GR/(name+'.pt'),weights_only=True,map_location='cpu')]
        out={}
        for swap in [0,1]:
            j=np.arange(len(a))^swap
            h=(a@a[j].transpose(0,2,1))*(dd@dd[j].transpose(0,2,1))
            target=mask@h@mask[j].transpose(0,2,1)
            k=kr[name][sel,::6,::6].reshape(-1,2)
            ref=k[np.arange(len(a)),j%2]
            need(np.allclose(target.sum((1,2)),ref,atol=.0002,rtol=.0001),'source')
            den=k[np.arange(len(a)),np.arange(len(a))%2]
            out['other' if swap else 'self']=(target/den[:,None,None]).mean(0).tolist()
        summary[name]=out
        print(name,'self',np.round(out['self'],4),'other',np.round(out['other'],4))
    save(R85/'sources.json',summary)
    # Predict one training-constraint projection, checking on the unused alias and reformulation.
    paths={}
    for key in kr.files:
        if key=='restricted':continue
        k=kr[key].astype(float)
        ab=k[:,0,6]
        amp=1-(ab**2/(k[:,0,0]*k[:,6,6]))
        need((amp>0).all(),'singular')
        z=np.stack([(k[:,i]-k[:,i^6]*ab[:,None]/k[:,i^6,i^6,None])/(k[:,i,i]*amp)[:,None]for i in (0,6)],1)
        z=relative(z)
        need(np.allclose(z[:,:,6],0,atol=.0002)and np.allclose(z[:,:,0],1,atol=.0002),'projection')
        paths[key]=dict(gain=z.mean((0,1)).tolist(),medianNorm=float(np.median(amp**-.5)),fraction=float(np.median(amp)))
        if key in ['B13D','B19D','B0O','B34D']:print(key,np.round(paths[key]['gain'],4),paths[key]['medianNorm'])
    save(R85/'projection.json',paths)
if __name__=='__main__':spans()
