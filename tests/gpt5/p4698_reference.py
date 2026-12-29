"""Exploratory old-object restriction to the current pairing rule, with frozen held quartets."""
from p4698_score import *
def run(tag):
    oldrows=np.load(base97/tag[0]/'arms.npz')
    newrows=np.load(R/tag[0]/'arms.npz')
    def get(a,old,index,edges):
        def extract(k):
            y=center(a[k])
            if old:
                if k=='base':y=y.repeat(3,0)
                return y.reshape(106,2,12,11)[index][:,:,edges]
            return y.reshape(56,24,4,11)[index][:,[16,22]]
        target=extract('dynamic')
        dif=lambda k:sq(extract(k)-target).sum(2)
        z=np.stack([dif('end12')-dif('end6'),dif('base')],2)
        m=len(index)
        w=np.vstack([np.ones(m),np.random.default_rng(4698).multinomial(m,np.ones(m)/m,size=4000)])
        a1,a2=(w@z.reshape(m,-1)).reshape(-1,2,2).transpose(2,0,1)
        return [ci(x)for x in (a1/a2).T]
    held=np.flatnonzero(np.arange(106)%3!=0)
    t=dict(oldAll=get(oldrows,True,held,list(range(12))),oldPair=get(oldrows,True,held,[0,3,8,11]),
           fresh=get(newrows,False,np.arange(40),None),repeat=get(newrows,False,np.arange(40,56),None))
    write(R/f'{tag}_reference.json',t)
    if tag=='llama':print(t)
if __name__=='__main__':
    for tag in MODELS:run(tag)
