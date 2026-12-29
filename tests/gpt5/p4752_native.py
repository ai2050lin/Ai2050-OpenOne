"""Map head and MLP IDs to signed context responses in both splits."""
from p4752_panel import *
import csv
def inspect_model(k):
    d=R/k
    D=read(d/'audit.json')['points'][-1]
    z=np.load(d/f'z{D-4}.npy',mmap_mode='r')[:4096].reshape(32,16,2,4,-1)
    ids=np.load(d/'units.npz')
    route=np.load(d/'profiles.npz')
    def contrasts(j,f):
        v=z[:,j,f].mean((0,1),dtype=np.float64)
        return v-v.mean(0)
    train=contrasts(slice(8),0);hold=contrasts(slice(8,None),1)
    A,B=route['attrFit'],route['attrHold']
    summary={}
    with (R/(k+'_edges.csv')).open('w',newline='',encoding='utf-8-sig')as stream:
        writer=csv.writer(stream)
        writer.writerow('task layer kind rank index discovery held_out other_memberships'.split())
        for i in range(4):
            group=ids['ids'][i]
            members={}
            for a,u in enumerate(group):
                roles=[tasks[j]for j,q in enumerate(ids['ids']) if j!=i and u in q]
                writer.writerow([tasks[i],D-4,'MLP product',a+1,u,train[i,u],hold[i,u],','.join(roles)])
            keep=np.argsort(-np.abs(A[:,i]).flatten())[:10]
            for a,u in enumerate(keep):
                j,h=np.unravel_index(u,A[:,i].shape)
                writer.writerow([tasks[i],j,'head mass',a+1,h,A[j,i,h],B[j,i,h],''])
            def match(g,h):return int((g*h>0).sum())
            summary[tasks[i]]=dict(neurons=match(train[i,group],hold[i,group]),heads=match(A[:,i].flatten()[keep],B[:,i].flatten()[keep]),
              acrossAllHeads=match(A[:,i],B[:,i]),nHeads=A[:,i].size)
        for a,u in enumerate(ids['ids'][4]):
            writer.writerow(['sense',D-4,'MLP response RMS times norm',a+1,u,ids['scores'][4,u],'',''])
    summary['union']=len(set(ids['ids'][:4].flatten().tolist()))
    summary['intersection']=len(set.intersection(*map(set,ids['ids'][:4])))
    summary['overlapWithSense']=len(set(ids['ids'][:4].flatten())&set(ids['ids'][4]))
    write(R/(k+'_native.json'),summary)
    print(k,summary)
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:inspect_model(k)
