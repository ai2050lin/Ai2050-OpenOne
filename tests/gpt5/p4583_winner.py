"""Exploratory: test signs for the best observed state predictor using locked distance rule."""
from p4583_eval import *
from p4583_causal import grouped
@t.inference_mode()
def bridge(p,d):
    _,_,log=b.entry(d)
    pt=R83/'axis1/local'
    def data(name):return t.load(pt/(name+'.pt'),weights_only=True,map_location='cuda')
    tr=data('basis')
    sel=np.array([not z['train']for z in p['design']['panel']['plants']])
    pp=p['design']['panel'];rr=pp['rows'];v=t.tensor(valid(rr),device='cuda')
    ow,part=t.where(v);ix=t.arange(len(part),device='cuda')-part
    u=tr['U'];h=full(CA/'h8.npy')
    init=padded((h-tr['x0'])@u,v)
    net=History('self');net.load_state_dict(data('self_joint'))
    _,seq=rollout(net,init[None],tr['sd'])
    h=h+tr['bias'].sum(0)+(seq[-1]-init)[v]@u.T
    ii=t.arange(11,device='cuda');prev=(.65**(ii[:,None]-ii-1)).tril(-1)
    log('roll',1,3)
    for i in range(12,24):
        a=gpu82('block'+str(i),'conditional')
        h=h+a[3]+features(h,a,v,prev,ix)@a[2]
    a=gpu82('read24','coef')
    y=(features(h,a,v,prev,ix)@a[2]).cpu().numpy()
    pos=np.load(FIT/'bias.npy');rv=un(references('v'))
    pos[10]=np.concatenate([rv[:,0],rv[:,0]-rv[:,1]],1).mean(0)
    y+=pos[part.cpu().numpy()];y[part.cpu().numpy()==0,1024:]=0
    real=un(np.load(CA/'v.npy'));errs=norm2((y-np.concatenate([real[:,0],real[:,0]-real[:,1]],1)).reshape(-1,1024)).reshape(-1,2)
    old=np.load(R83/'axis2/local/transfermetric.npz')['v'][:,:,labels.index('self_joint')]
    need(np.allclose(errs[sel[ow.cpu().numpy()//4]],old,rtol=1.e-4,atol=.0001),'forecast')
    log('readout',2,3)
    scores=np.load(CA/'score.npy').astype(float);err=np.var(scores-scores[:,9:10],axis=-1)
    fam=np.array([z['family']for z in pp['plants']])
    n=len(sel);sizes=valid(rr).sum(1);off=sizes.cumsum()-sizes
    z=np.zeros((n,3));detail=[]
    for i,size in enumerate(sizes):
        plant=i//4
        if not (sel[plant]and sel[plant^1]and sizes[i^2]==sizes[i^6]):continue
        def gap(j):
            prefix=off[j]+((np.arange(size)+.5)*sizes[j]/size).astype(int)
            diff=y[off[i]:off[i]+size]-y[prefix]
            return np.square(diff.astype(float).reshape(size,2,1024)).sum((0,2))
        delta=gap(i^6)-gap(i^2);truth=err[i,3]-err[i,2]
        z[plant,:2]+=.5+.5*np.sign(delta*truth);z[plant,2]+=1
        detail.append([i,*delta,truth])
    np.save(d/'sign.npy',detail)
    need(len(detail)==1884,'matched')
    out={key:grouped(fam)(z[:,i],z[:,2],z[:,2]>0)for i,key in enumerate('VD')}
    save(d/'sign.json',out);print(out);log('done',3,3)
if __name__=='__main__':
    p=initial82('sign1');p.update(phase=4583,parent=PRE82)
    p['design']=dict(protocol=sha(R83/'protocol.md'),rule=sha(R83/'bridge.md'),panel=jsonread(PA),scope='CUDA locked distance for exploratory best surrogate <1h')
    for z in Path(__file__).parent.glob('p458[23]_*.py'):p['code'][z.name]=sha(z)
    b.gpu.__globals__['D']=R83;b.gpu(p,bridge)
