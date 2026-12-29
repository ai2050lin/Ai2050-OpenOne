"""Exploratory fixed-scale sensitivity control for the cross-readout ratio."""
from p4725_score import *
def scaled(tag):
    d=R/tag;ds=read(R/f'{tag}.json')['records']
    sel=[i for i,r in enumerate(ds)if r['group']=='fresh'and r['form']=='n']
    y=np.load(d/'scores.npy').astype(float)[:,sel]
    sq=np.stack([(center(np.take(y-y[:1],cols,axis=-1))**2).mean((2,5))for cols in ranges25],-1)
    n=len(sel)
    def calc(s):
        # same scale for every receiver and readout, average matched-task midpoint MSE
        den=(s[...,1,:,0,0]+s[...,1,:,1,1])*.5
        cube=np.zeros(s.shape[:-4]+(2,)*4)
        for r in [0,1]:
            for h,a,i,j in [(r,r,2,4),(1-r,1-r,12,13),(r,1-r,15,16),(1-r,r,17,18)]:
                cube[...,h,a,r,:]=((s[...,i,:,r,:]-s[...,j,:,r,:])/den[...,None]).mean(-2)
        return decompose(cube)
    batch=(weights(n)@sq.swapaxes(0,1).reshape(n,-1)).reshape(-1,23,2,2,2)
    res=dict(fixedScale=ci(calc(sq.sum(1)),calc(batch)),rms=sq[1].mean((0,1))**.5)
    write(d/'scale.json',serialize(res))
    print(tag,np.round(res['fixedScale'],3),np.round(res['rms'],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:scaled(tag)
