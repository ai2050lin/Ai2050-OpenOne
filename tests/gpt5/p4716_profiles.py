"""Exploratory scale map. Keep positions and donor identities fixed across steps."""
from p4716_score import *
def profile(tag):
    path,d,v,p=testdata(tag)
    curves=[]
    for j in range(2):
        with np.load(path/f'test{j}.npz')as src:
            s=src['states'].astype(float)
            a=s[:,1:17].reshape(len(s),4,2,2,N,2)
            b=s[:,17:25].reshape(len(s),4,1,2,N,2)
            curves.append(np.concatenate([a,b],2).transpose(4,5,1,2,3,0))
    z=np.stack(curves,2)/steps[None,None,None,None,:,None,None]
    # RMS norm from the midpoint at each layer, not a signed Jacobian.
    rms=np.sqrt((z*z).mean((0,1,2,3,5)))
    ratio=[ci(np.sqrt(sums(z[...,j+1,:,:]-z[...,j,:,:])/sums(z[...,j,:,:]))) for j in range(2)]
    out=dict(scaleByBlock=rms.tolist(),startBlock=14,normDrift=ratio)
    q=read(R/f'{tag}_behavior.json')['XY']
    stable=q['masks']['different']
    meanZero=lambda a:a-a.mean(0)
    for k in tasks:
        rows=[]
        for j in range(3):
            y=v[k][...,j,:]
            h=p[k][3,...,j,:]
            e=meanZero(y)
            f=meanZero(h)
            donorOnly=residual(y)
            # Direct calculation using axis-centred RKHS residuals as diagnostic.
            rows.append(dict(rms=float(np.sqrt((y*y).sum(-1).mean())),donorCenteredEnergy=float((donorOnly**2).sum()/(y**2).sum()),
                spread=float(np.linalg.norm(f)/np.linalg.norm(e)),cos=float((e*f).sum()/np.linalg.norm(f)/np.linalg.norm(e)),
                donorMeanR=ci(1-var(y-p[k][4,...,j,:])/var(y)),stableDifferent=ci(1-var((y-h)[stable])/var(y[stable])),
                byDonor=[ci(1-var((y-h)[:,:,:,i])/var(y[:,:,:,i]))for i in range(4)]))
        out[k]=rows
    # Scale of numerical disagreement in scores across separate forward paths.
    e=cen(d['native']-d['natural'][...,::-1,:])
    floor=float(np.sqrt((e*e).sum(-1).mean()))
    out['nativeErrorRms']=floor
    out['secondNumeratorRms']=[out['curvature'][j]['rms']*h**2 for j,h in enumerate(steps)]
    out['example']={}
    for k in tasks:
        out['example'][k]=dict(measured=v[k][0,0,0,0].tolist(),forecast=p[k][3,0,0,0,0].tolist())
    order=np.argsort([float(x[0]) for x in p['h141'][0]])
    out['mixtureEffectiveN']=(1/(p['h141']**2).sum(-1)).tolist()
    write(R/f'{tag}_profile.json',out)
    np.savez(R/f'{tag}_depth.npz',byBlock=z.astype(np.float32))
    print(tag,'replay',floor,'curvature numerators',out['secondNumeratorRms'],'depth',rms[:,[0,11,-1]])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:] or MODELS:profile(tag)
