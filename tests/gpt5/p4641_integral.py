"""Post hoc quadrature audit on orange edits. Never used for forecasting."""
from p4641_path import *
def run():
    check_write(Z,1<<24)
    p=np.load(valid41('probe1')/'tape.npz')
    a=[np.load(valid41('step'+str(i))/'step.npz')for i in [1,2,3]]
    v=np.array([p['v0'],p['v1'],*[o['v']for o in a]])
    y=np.array([p['old'],p['q'],*[o['y']for o in a]])
    def center(u):return u-u.mean(-1,keepdims=True)
    v=center(np.insert(v,9,0.,axis=-1));actual=center(y[-1]-y[0])
    panel=read(M/'guard.json')['cases']
    ok=np.array([c['ok7']for c in panel])
    pred={'initial':v[0],'firstQuarter':4*center(y[1]-y[0]),'quadratic':center(np.insert(p['quad'][-1],9,0.,axis=-1)-y[0]),'trap':(v[0]+2*v[1:-1].sum(0)+v[-1])/8,'simpson':(v[0]+4*v[1]+2*v[2]+4*v[3]+v[4])/12}
    out={}
    for name,sl in [('sci',slice(0,2)),('alias',slice(2,4)),('guard',slice(4,None))]:
        def sel(u):return u[ok,sl]
        def rms(u):return float(np.sqrt(np.mean(np.sum(sel(u)**2,axis=-1)/5)))
        stat=dict(change=rms(actual),startSlope=rms(v[0]),endSlope=rms(v[-1]),rawFlips=int(sum((sel(y[0]).argmax(2)!=sel(y[-1]).argmax(2)).ravel())))
        for k,b in pred.items():
            stat[k]=dict(error=rms(actual-b),miss=int((sel(y[0]+b).argmax(2)!=sel(y[-1]).argmax(2)).sum()))
        out[name]=stat
    write(Z/'integral.json',out)
    print(out['guard'])
if __name__=='__main__':run()
