"""Exploratory analysis of the measured eight cells. No advance prediction claim."""
from p4627_effects import *
def main():
    check_write(U,1<<24)
    out={}
    for tag in ['fit1','test2']:
        b=verify27(tag)
        y=np.load(b/'y.npy').astype(float)
        z=[contrast(y,i)for i in range(3)]
        f={}
        for role,x in zip(['flower','leaf','order'],z):
            loss=lambda a:avg((a-x[0])**2)
            err=loss(x[7])
            single=sum(x[i]-x[7]for i in [3,5,6])+x[7]
            second=x[7]+x[1]+x[2]+x[4]-x[3]-x[5]-x[6]
            f[role]=dict(restore=[ratio(loss(x[m]),err)for m in [6,5,3]],linear=ratio(loss(single),err),second=ratio(loss(second),err),linear_gain=ci(loss(x[3])-loss(single)),power=[ci(avg(x[m]**2))for m in [0,7,15]])
        # signed, common 11-dimensional space, compare a wrong pairing via circular shift
        f['geometry']={}
        for op,i,j in [('re_read',0,4),('early',0,3),('delta',0,None)]:
            x,v=[a[i]-(a[j]if j!=None else 0)for a in z[:2]]
            same=angle(x,v)
            rotated=angle(x,np.roll(v,1,axis=0))
            cross=angle(x,v[:,::-1])
            a=avg(same);b=avg(cross)
            f['geometry'][op]=dict(same=ci(a),wrong=ci(avg(rotated)),alias=ci(b),gap=ci(a-b),byOrder=[ci(same[:,:,h].mean(1))for h in [0,1]],crossOrder=ci(avg(angle(x,v[:,:,::-1]))))
        out[tag]=f
    write(U/'reuse.json',out)
    print(out['test2'])
if __name__=='__main__':main()
