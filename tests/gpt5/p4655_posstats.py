from p4655_factor import *
def stats(tg):
    p=B/(tg[0]+'5');spec=read(p/'spec.json')
    y=np.load(p/'scores.npy').astype(float);a=blue(y)
    stats={}
    for key,v in zip(['natural','learned','gain'],[a[0],a[1],a[1]-a[0]]):
        tr=v[:,[1,0]]-v[:,:2];d={}
        for k in [8,14,26]:
            t=[v[:,[spec.index([j,k,m])for j in [0,1]]]-v[:,:2] for m in [1,2,3]]
            q0={name:recovery(tr,m,group)for name,m in zip(['words','colorIs','both','sum'],t+[t[0]+t[1]])}
            q0['interactionRms']=rms(t[2]-t[0]-t[1])
            q0['advWords']=boot((tr-t[1])**2-(tr-t[0])**2)
            q0['rice']=[(v[example,:2]+m[example]).tolist()for m in t]
            d[k]=q0
        stats[key]=d
    write(B/(tg+'_positions.json'),stats)
    print(tg,[(k,[[r[j][0]for j in ('words','colorIs','both','sum')]for r in rows.values()])for k,rows in stats.items()])
if __name__=='__main__':
    import sys
    for t in sys.argv[1:]or tags:stats(t)
