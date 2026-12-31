"""Post-hoc endpoint sensitivity: compare two content pieces with the registered three-token metric."""
from p4756_score import *
def check(k):
    d=R/k;doc=read(R/(k+'.json'))
    def cut(a):
        u=a.astype(float).copy();u[:,:,2]=0
        return rb(u)*1.5
    raw=np.load(d/'effects.npz')['lp']
    z=rb(raw);a=cut(raw);f=cut(np.load(d/'foil.npz')['lp'])
    natural=cut(np.load(d/f"lens{doc['model']['blocks']}.npz")['lp'])
    loss=a[0,0]-a[3,0];foil=natural[1:,0]-f[:,0]
    def correct(x):return x[:,0]>abs(x[:,1])
    ok=correct(a);reg=correct(z)
    out=dict(wins=ok.sum(1).tolist(),flipByPeriod=int(((a[0,0]+a[0,1]>0)!=(z[0,0]+z[0,1]>0)).sum()+
         ((a[0,0]-a[0,1]>0)!=(z[0,0]-z[0,1]>0)).sum()),eligible=int((ok[0]&~correct(natural)[1]&~correct(natural)[2]).sum()),
         firstLost=(TRAIN+2*np.flatnonzero(ok[0]&~ok[3])).tolist(),registeredLost=(TRAIN+2*np.flatnonzero(reg[0]&~reg[3])).tolist(),
         trueVsWrong=ci(natural[0,0]-natural[1,0]),damage=ci(loss),moreWrong=ci(loss-foil[0]),moreIt=ci(loss-foil[1]),
         vsControl=ci(a[4,0]-a[3,0]),gain=ci(a[9,0]-a[3,0]),vsRandom=ci(a[9,0]-a[12,0]),vsShuffle=ci(a[9,0]-a[11,0]))
    if k=='llama':
        out['tongue']={key:dict(tokenLogP=raw[j,[248,248+N,249,249+N]].tolist(),rAndB=z[j,:,60].tolist(),withoutPeriod=a[j,:,60].tolist()) for j,key in enumerate(A)}
    write(R/(k+'_period.json'),out)
    print(k,'flip',out['flipByPeriod'],'double',out['wins'][0],'lost',out['firstLost'],out['registeredLost'],'damage',out['damage'],'vsWrong',out['moreWrong'])
if __name__=='__main__':
    for k in MODELS:check(k)
