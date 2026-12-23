"""Secondary checks for how much of KV forecasting is shared across plants."""
from p4577_ahead import *
def run():
    ensure()
    p=np.load(A/'ahead.npy').astype('f8')
    names=jsonread(A/'ahead.json')['models']
    uid=splits['new']
    data={}
    for i in range(2):
        for j in range(2):
            y=target(j)[TRAIN:,1].reshape(-1,4,11)
            pred=p[i,j,:,:,1].reshape(len(uid),4,len(names),11)
            both=np.concatenate([y[:,:,None],pred],2)
            def gain0(z):
                loss=mse(z[:,:,:1]-z[:,:,1:]).sum(1)
                zero=mse(z[:,:,:1]).sum(1)
                bx=np.zeros((N,len(names)));den=np.zeros((N,1))
                bx[uid]=loss;den[uid]=zero
                g=1-boot(bx,uid)/boot(den,uid)
                c=names.index('nameQueryX')
                return {'gain':dict(zip(names,ci(g))),'interactionMinus':dict(zip(names,ci(g[:,c:c+1]-g)))}
            centered=both.copy()
            for k in np.unique(gen[uid]):
                sel=gen[uid]==k
                centered[sel]-=centered[sel].mean(0)
            contrast=both[:,::2]-both[:,1::2]
            data[str(i)+str(j)]=dict(total=gain0(both),within=gain0(centered),focus=gain0(contrast))
            print(i,j,'within',np.round(data[str(i)+str(j)]['within']['gain']['nameQueryX'],4),'focus improvement vs additive',
              np.round(data[str(i)+str(j)]['focus']['interactionMinus']['nameQuery'],4))
    save(A/'specificity.json',data)
if __name__=='__main__':
    with threadpool_limits(limits=4):run()
