"""Sensitivity controls. Compare same incoming signal across recipients after subtracting identity."""
from p4655_score import *
def measure(tg):
    p=B/(tg[0]+'2')
    rows=read(B/(tg+'.json'))
    length=np.array([len(rows[i*8]['ids'])for i in ids])
    ix=np.load(p/'donors.npz')['inverse']
    assert (gold[ix[1]]==gold).all() and (gold[ix[2]]!=gold).all()
    obs=np.load(p/'local.npz');end=obs['end'];name=obs['name'];ar={}
    for lo,hi in bands:
        res={}
        for place,h in zip(['end','name'],[end,name]):
            v=h[lo:hi,...,0].mean((0,3))
            assert (h[lo:hi,...,1]>0).all()
            sel=length[ix]==length
            row=dict(sameTailAdv=boot(v[1,:,0]-v[0,:,1]),rice=v[:,example,:].tolist(),
                  ownTailAdv=boot(v[0,:,1]-v[2,:,0]),colorAdv=boot(v[1,:,0]-v[2,:,0]))
            for j in (1,2):
                m=sel[j]
                row['match'+str(j)]=dict(n=int(m.sum()),blocks=len(set(group[m])),
                    sameTailAdv=bootstrap((v[j,:,0]-v[0,:,1])[m],group[m]))
            m=sel.all(0)
            row['matchColor']=dict(n=int(m.sum()),blocks=len(set(group[m])),colorAdv=bootstrap((v[1,:,0]-v[2,:,0])[m],group[m]))
            res[place]=row
        ar[str(lo)+'-'+str(hi-1)]=res
    write(B/(tg+'_transfer.json'),ar)
    print(tg,ar['8-13']['end'],ar['26-31']['end'])
if __name__=='__main__':
    for t in tags:measure(t)
