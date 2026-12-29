"""Exploratory: Does the shared readout preserve the part that differs between receivers?"""
from p4729_score import *
def analyze(tag):
    d=R/tag;tr=np.load(d/'trace.npy')[-1].astype(float)
    keys=read(d/'arms.json')
    def readout(suffix):
        def arm(index):
            return tr[keys.index(index+suffix+'+')]-tr[keys.index(index+suffix+'-')]
        y=np.stack([arm('00'+str(k))for k in range(4)],1)
        y=center(y[...,words]).reshape(N,2,2,2,2,4,15)*.5
        # flip physical sign of second side to match direction presented to the first side
        shared=(y[:,:,0]-y[:,:,1])*.5
        diff=(y[:,:,0]+y[:,:,1])*.5
        return shared,diff
    a,b=readout('full');p,r=readout('proj');u,v=readout('rest')
    def cos(x,y):
        inner=(x*y).reshape(N,-1).sum(1)
        return ci((allw@inner)/np.sqrt((allw@ss(x))*(allw@ss(y))))
    stats={}
    for model,(x,y)in dict(all=(a,b),projected=(p,r),rest=(u,v)).items():
        stats[model]=dict(common=rec(a,x),individual=rec(b,y),alias_cos=cos(y[:,:,0],y[:,:,1]),
                     gap_share=ratio(ss(y),ss(x)+ss(y)),common_cos=cos(x[:,:,0],x[:,:,1]))
    pred=np.load(d/'forecast.npy').reshape(-1,N,4,4,2,15)
    Y=np.load(d/'source.npz')['Y'].reshape(N,4,4,2,15)
    split={}
    for name,fn in [('same',lambda z:z[:,:2]),('other',lambda z:z[:,2:]),
                    ('color',lambda z:center(z[...,0,:11])),('season',lambda z:center(z[...,1,11:])),
                    ('group',lambda z:z[...,:11].mean(-1)-z[...,11:].mean(-1))]:
        split[name]=[rec(fn(Y),fn(pred[k]),new)for k in [0,8,14,-1]]
    write(d/'diff.json',dict(physical=stats,XW=split))
    print(tag,'proj common/diff, share, alias cos',*[round(i[0],4)for i in [stats['projected']['common'],stats['projected']['individual'],stats['all']['gap_share'],stats['all']['alias_cos']]])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:analyze(tag)
