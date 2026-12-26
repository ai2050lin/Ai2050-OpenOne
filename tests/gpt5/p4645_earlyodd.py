"""Exploratory parity constraint on stored early forecasts. Zero test-time intervention used."""
from p4645_score import *

def run(tag):
    check_write(Y,1<<24)
    p=verified45(tag[0]+'map1')
    ix=np.load(p/'index.npz');te=ix['test']
    a=np.load(Y/(tag+'_items.npz'));pred=np.load(p/'predictions.npz')
    f=a['group'];y=a['margin'];r=np.arange(len(f))^1
    target=y[:,7]-y[:,0];u=y[:,0].argmax(1);v=y[:,7].argmax(1)
    report={}
    for key in ['char','h0','h8','h14','joint']:
        hat=pred[key][te]
        first=hat[:,0].argmax(1);raw=hat[:,1]+hat[:,2]+hat[:,4]
        def err(x):return sq(x-target)
        def entry(delta):
            last=(hat[:,0]+delta).argmax(1)
            return dict(gain=ratio(f,sq(target)-err(delta),sq(target)),
                overDirect=ratio(f,err(hat[:,7])-err(delta),err(hat[:,7])),
                hits=int(sum((first==u)&(last==v)&(u!=v))),fp=int(sum((first!=last)&(u==v))))
        report[key]=dict(single=entry(raw),odd=entry((raw-raw[r])/2),direct=entry(hat[:,7]),paired=entry((hat[:,7]-hat[r,7])/2))
    write(Y/(tag+'_earlyodd.json'),report)
    print(tag,report['h14'])
if __name__=='__main__':run(sys.argv[1])
