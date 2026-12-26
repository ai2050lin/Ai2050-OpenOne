from p4615_score import *
def split():
    check_write(T,1<<22)
    out={}
    for tag in ['qwen','glm']:
        z=np.load(T/(tag+'_kernel.npz'))
        whole={}
        for kind,mask in [('all',np.ones(32,bool)),('pass',z['eligible'])]:
            if mask.sum()<2:continue
            y,d,m,p=[z[k][mask,0,:,4:6] for k in ['actual','difference','mix','pred']]
            for h,k in [('even',1),('odd',-1)]:
                e=[(x[:,0]+k*x[:,1])/2 for x in [y,d,m,p]]
                def mse(a):return ((a-e[0])**2).mean(1)
                r=[mse(a)for a in [0,*e[1:]]]
                whole[kind+'_'+h]=dict(avg=[ci(a.mean(1))for a in e],rms=[float(a.mean()**.5)for a in r],gain=ci(r[0]-r[3]),addT=ci(r[2]-r[3]),addM=ci(r[1]-r[3]))
        out[tag]=whole
    write(T/'split.json',out)
    print(out['qwen']['all_even'],out['qwen']['all_odd'])
if __name__=='__main__':split()
