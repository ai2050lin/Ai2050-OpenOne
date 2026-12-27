"""Secondary paired contrasts, pooled over the three rotations within each object."""
from p4691_score import *
def check(tag):
    y,ref,z,est=inputs(tag)
    pick=12 # cherry
    report={}
    case=dict(rows=read(B/f'{tag}_test.json')[2*pick:2*pick+2],raw=z['base'][2*pick:2*pick+2].tolist(),
              prediction=est['joint'][:,pick].mean(0).tolist())
    for k in [8,14]:
        def arm(label):
            return center(np.stack([z[f'{k}_{r}_{label}']for r in range(3)])).reshape(3,96,2,11)
        target=y.argmax(-1)
        changed=target[:,0]!=target[:,1]
        d=arm('ownD')
        bad=arm('wrongD')
        diff=(((y-bad)**2-(y-d)**2).mean((0,2,3)))
        rec={}
        # Swap the residual for a within-class wrong object: does the result follow the donor?
        donor=(np.arange(96)+24)%96
        want=target[donor,::-1]
        valid=target!=want
        for key,arr in [('removed',arm('noD')),('same',d),('wrong',bad)]:
            win=arr.argmax(-1)
            rec[key]=dict(contrasts=int(valid.sum()),follows=float((win==want)[:,valid].mean()),
                          preserves=float((win==target)[:,valid].mean()))
        rec['advantage']=dict(changed=ci(diff[changed]),stable=ci(diff[~changed]))
        # Across-rotation subspace overlap for a fixed state and prompt.
        tr=np.load(B/(tag[0]+'t')/f'f{k}.npy')[:,2:].reshape(3,24,2,-1)
        te=np.load(B/tag[0]/f'f{k}.npy')[:,2:].reshape(96,2,-1)
        common=[];residual=[];directions=[]
        for i in range(3):
            per=[]
            for f in [0,1]:
                centers=tr[i,:,f].reshape(8,3,-1).mean(1)
                q=np.linalg.qr((centers[1:]-centers[:1]).T)[0]
                x=te[:,f]-centers.mean(0)
                part=(x@q)@q.T
                per.append((q,unit(part),unit(x-part)))
            for j in range(i):
                for f in [0,1]:
                    q,u,v=per[f]
                    b,a,w=directions[j][f]
                    common.append((u*a).sum(-1))
                    residual.append((v*w).sum(-1))
            directions.append(per)
        rec['commonCos']=ci(np.mean(common,0))
        rec['residualCos']=ci(np.mean(residual,0))
        report[k]=rec
        case[k]={label:arm(label)[:,pick].tolist()for label in ['noC','noD','ownD','wrongD','ownC','neither']}
    write(B/f'{tag}_extra.json',report)
    write(B/f'{tag}_case.json',case)
    for label in ['raw','prediction']:
        for values in case[label]:
            print(tag,label,[(colors[j],round(values[j],4))for j in np.argsort(values)[-3:][::-1]])
    print('hs14',report[14])
if __name__=='__main__':
    for tag in sys.argv[1:]or models:check(tag)
