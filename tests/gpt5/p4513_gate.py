"""Check softmax decomposition and measure the item-specific part of the gate."""
from p4513_base import *
GR13=BASE13/'gate'
SPEC13='Use matched PV and PKV queries. Check relative Frobenius error of full H increment in both blocks. Measure shift of part probability with logit K change and actual LSE across other positions. Secondary approximate by other-family card means by head and direction: delta probability, delta logit given native initial odds, and denominator given actual logits. Compare in both frames, no blind inference. R>.5 and gain>=.1 lower>0 over simple delta probability in all 8 cells per layer to retain a gate estimate. B26 Q and rest decomposition post hoc, no direct output inference.'
def gate13(data):
    peer=np.arange(N)^4;d=128
    K=f64(data['partK']).repeat(5,1)
    V=f64(data['partV'])[peer].repeat(5,1)
    Q=f64(data['q'])
    z0=(Q*K[:,None]).sum(-1)/np.sqrt(d);z1=(Q*K[peer,None]).sum(-1)/np.sqrt(d)
    r=data['logother'].astype(float)
    return z0,z1,r,V
def sigmoid13(x):return 1/(1+np.exp(-x))
def analyze_gate(q,log):
    out={};rows=[];cases=[];f=fam(q)
    weights=(f[None]!=f[:,None]).astype(float);weights/=weights.sum(1,keepdims=True)
    def train(t):return (weights@t[:680].reshape(85,2,4,40).mean(2).reshape(85,-1)).reshape(85,2,1,40)
    def part(x,j,k):return x.reshape(2,85,2,4,40)[j,:,k]
    for l in [25,26]:
        data=np.load(D13/f'b{l}.npz');s=out[str(l)]={}
        z0,z1,r,V=gate13(data)
        a0=sigmoid13(z0-r);a1=sigmoid13(z1-r);da=a1-a0
        need(np.isfinite(da).all(),'gate')
        for h,path in enumerate(['PV','PKV']):
            reg=s[path]={};v=V
            diff=(f64(data['H1'][:,h])-f64(data['H0'][:,h])).reshape(N,40,128)
            mean=data['meanOther'][:,h].astype(float)
            direct=data['F'][:,h].astype(float).reshape(N,40,128);comp=diff-direct
            ef=da[:,h,:,None]*v;ec=-da[:,h,:,None]*mean
            rel=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(a))
            reg['relative']=rel(diff,ef+ec);reg['focusError']=rel(direct,ef);reg['compError']=rel(comp,ec)
            reg['valid']=bool(reg['relative']<.05)
            p0=a0[:,h];p1=a1[:,h];change=da[:,h]
            md=train(change);mz=train((z1-z0)[:,h]);mr=train(r[:,h])
            for j,fr in enumerate(FRAMES):
                for k,direction in enumerate(['flower','fruit']):
                    key=fr+'_'+direction;tag=str(l)+'_'+path+'_'+key;panel=reg[key]={}
                    u=part(change,j,k);before=part(z0[:,h],j,k);after=part(z1[:,h],j,k);other=part(r[:,h],j,k)
                    pred=sigmoid13(before-other+mz[:,k])-sigmoid13(before-other)
                    avg=sigmoid13(after-mr[:,k])-sigmoid13(before-mr[:,k])
                    ctrl=np.broadcast_to(md[:,k],u.shape)
                    for name,p in [('logit',pred),('denom',avg),('mean',ctrl)]:
                        val=trial12(draw12(q),u,p,ctrl if name!='mean' else 0*u)
                        rows.append(simple12(tag,l,name,val));panel[name]=val
                    mask=(np.arange(N)//680==j)&(np.arange(N)//4%2==k)
                    energy=lambda t:float(norm(t[mask]).sum())
                    den=energy(diff)
                    panel['focus']=energy(direct)/den;panel['competition']=energy(comp)/den
                    panel['cross']=1-panel['focus']-panel['competition']
                    for a in range(40):
                        cases.append(dict(case=tag+'_'+str(a),layer=l,path=path,frame=fr,source=direction,head=a,
                            initial=float(p0[mask,a].mean()),switched=float(p1[mask,a].mean()),delta=float(change[mask,a].mean()),
                            rms=float(np.sqrt(np.mean(change[mask,a]**2))),share=energy(diff[:,a])/den))
            log(str(l)+' '+path,2*(l-25)+h+1,4)
        if l==25:
            need(np.array_equal(z0[:,0],z0[:,1]) and np.array_equal(r[:,0],r[:,1]),'equal upstream')
        else:
            y=a1[:,1]-a1[:,0]
            num=sigmoid13(z1[:,1]-r[:,0])-a1[:,0]
            den=sigmoid13(z1[:,0]-r[:,1])-a1[:,0]
            s['upstream']=dict(numerator=score0(y,num),other=score0(y,den),sum=score0(y,num+den))
    return dict(metrics=out),cases,rows
if __name__=='__main__':step13(GR13,analyze_gate,SPEC13)
