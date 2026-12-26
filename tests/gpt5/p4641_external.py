from p4641_score import *
def run():
    check_write(Z,1<<27);assert not (Z/'external.json').exists()and not (Z/'opposite1').exists()
    rows,ix,d=truth();ids=np.arange(1,len(d),2)
    v=d[ids];b=v[:,0];z=np.load(Z/'forecast.npz')['full'][ix[ids]]
    def slope(v):return v[:,3]-v[:,2]
    def est(a,u):return np.stack([a,a+u,a-u],1)
    out={'local':est(b,slope(v)),'whole':est(b,v[:,1]),'zero':est(b,b*0),'free':est(z[:,0],slope(z)),'freeDelta':est(b,slope(z))}
    tr=read(Z/'fit1/audit.json')['ix']
    w=np.load(M/'fit1/y.npy').astype(float);last=np.load(Z/'fit1/y.npy')[1].astype(float)
    u=w[1]+w[0]-2*last;u-=u.mean(1,keepdims=True)
    out['mean']=est(b,u.mean(0))
    for j,k in enumerate(['aliasD','sameC','aliasC']):
        h=d[ids^[2,1,3][j]];out[k]=est(b,slope(h));out[k+'Start']=est(h[:,0],slope(h))
    for k in [2,3,4,6,11]:
        sel=np.argsort(-b,axis=1)[:,:k]
        keep=np.zeros_like(b,bool);np.put_along_axis(keep,sel,True,1)
        out['top'+str(k)]=np.where(keep[:,None],out['local'],-1e6)
    pair=np.load(M/'pairs.npz')['pp'][read(M/'challenge.json')['keep']]
    lut={i:j for j,i in enumerate(ix[ids])}
    p=np.array([[lut[4*a+1],lut[4*h+1]]for a,h in pair])
    bad=np.arange(len(v));bad[p]=p[:,::-1]+1
    out['wrong']=est(b,slope(v[bad]))
    np.savez(Z/'external.npz',**out)
    write(Z/'external.json',dict(time=time.strftime('%F %T'),pairs=p.tolist(),files={v.relative_to(ROOT).as_posix():sha(v)for v in [Z/'external.npz',Z/'external.md',Z/'lock.json',Z/'hold1/done.json',Path(__file__),Path(__file__).with_name('p4641_opposite.py'),Path(__file__).with_name('p4641_score.py')]}))
if __name__=='__main__':run()
