"""Free-roll substep test and frozen V readout. Target states only for scoring/teacher diagnostics."""
from p4583_learn import *
from p4583_causal import CA
TR=R83/'learn2/local'
EV=R83/'eval2/local'
def loadpt(name):
    return t.load(TR/(name+'.pt'),map_location='cuda',weights_only=True)
labels=['position','direct','old']+[kind+'_'+mode for kind in kinds for mode in ['teacher','joint']]+['ablate','oracle']
def gpu82(file,key):
    with np.load(FIT/(file+'.npz')) as a:
        return [t.tensor(a[k],device='cuda',dtype=t.float32) for k in ['mu','P',key]+(['bias']if key!='coef'else [])]
def unit(x):return F.normalize(x,dim=-1,eps=1e-7)
def features(x,layer,v,prev,ix):
    z=unit((x-layer[0])@layer[1])
    u=z.new_zeros((*v.shape,z.shape[-1]));u[v]=z
    c=unit((prev@u)[v])
    return t.cat((z,c,unit(z.flip(-1)*(c+.5*z[ix]).roll(17,-1))),1)
def sse(x):return (x*x).sum(-1,dtype=t.float64)
def getErr(h,y,u):
    centered=y-h-u
    return sse(y-h),sse(centered),centered
@t.inference_mode()
def evaluate83(p,d):
    tt,_,log=b.entry(d)
    train=loadpt('basis')
    U,x0,bias,sd=[train[k]for k in ('U','x0','bias','sd')]
    B=bias.cumsum(0)
    layers=[gpu82('block'+str(i),'conditional')for i in range(24)]
    head=[gpu82('read'+str(i),'coef')for i in (0,24)]
    pos=np.load(FIT/'bias.npy')
    rv=un(references('v'))
    pos[10]=np.concatenate([rv[:,0],rv[:,0]-rv[:,1]],1).mean(0)
    pos=t.tensor(pos,device='cuda')
    ii=t.arange(11,device='cuda')
    prev=(.65**(ii[:,None]-ii-1)).tril(-1)
    def panel_eval(tag,rr,h8,h14,vtrue,mask,batches):
        v=t.tensor(valid(rr),device='cuda')
        ow,part=t.where(v)
        index=t.arange(len(part),device='cuda')-part
        target=t.cat([vtrue[:,0],vtrue[:,0]-vtrue[:,1]],1)
        base=pos[part].clone();base[part==0,1024:]=0
        init=padded((h8-x0)@U,v)
        def feat(x,layer):return features(x,layer,v,prev,index)
        def run(h,lo,hi):
            for a in layers[lo:hi]:h=h+a[-1]+feat(h,a)@a[2]
            return h
        def read(h,j):
            a=head[j];y=base+feat(h,a)@a[2];y[part==0,1024:]=0
            return y
        if not tag:
            true=[init];ss=[];raw=[];h=h8
            for i in range(12):
                y=full(TEST/f's{i+1}.npy')
                a,c,e=getErr(h,y,bias[i])
                q=e@U
                true.append(true[-1]+padded(q,v))
                m,r,er=getErr(h8,y,B[i])
                ss.append(t.stack([a,c,sse(q),m,r,sse(er@U)],1))
                h=y
            true=t.stack(true)
            ss=t.stack(ss)
            tstep=(true[1:]-true[:-1])[:,v]
            cumulative=tstep.cumsum(0)
            need(t.allclose(cumulative[-1],(h14-h8-B[-1])@U,atol=1e-4),'substeps')
            np.save(d/'truth.npy',ss.cpu().numpy())
        results=[];errs14=[];bridge={}
        if tag:
            pairs=np.nonzero(mask)[0]; rev=np.full(len(mask),-1);rev[pairs]=np.arange(len(pairs))
            other=t.tensor(rev[pairs^1],device='cuda')
            widths=v.sum(1);off=widths.cumsum(0)-widths
            def distances(vec):
                def dis(i):
                    idx=off[i]+((2*part+1)*widths[i]//(2*widths[ow]))
                    vals=sse((vec-vec[idx]).reshape(-1,2,1024))
                    return t.zeros((len(v),2),dtype=t.float64,device='cuda').index_add_(0,ow,vals)
                tmp=other[ow//4];alt=ow^2;wrong=tmp.clamp_min(0)*4+alt%4
                r=dis(wrong)-dis(alt)
                r[other.repeat_interleave(4)<0]=float('nan')
                return r.cpu().numpy()
            bridge['trueV']=distances(target)
        for k,label in enumerate(labels):
            if label=='position':pred=base;hat=h8
            elif label=='direct':pred=read(h8,0);hat=h8
            elif label in ('old','oracle'):
                hat=run(h8,0,12)if label=='old'else h14
                pred=read(run(hat,12,24),1)
            else:
                key='cross_joint' if label=='ablate' else label
                net=History(key.split('_')[0])
                net.load_state_dict(loadpt(key))
                ab=label=='ablate'
                delta,seq=rollout(net,init[None],sd,ab)
                hat=h8+B[-1]+(seq[-1]-init)[v]@U.T
                pred=read(run(hat,12,24),1)
                if not tag:
                    one=(net(true[:-1],slice(None),ab)*sd)[:,v]
                    free=(delta*sd)[:,v]
                    def loss(dif,o):
                        return ss[:,:,o+1]-ss[:,:,o+2]+sse(dif)
                    diag=t.stack([loss(one-tstep,0),loss(free-tstep,0),
                        loss(one.cumsum(0)-cumulative,3),loss(free.cumsum(0)-cumulative,3)],-1)
                    need(t.allclose(diag[-1,:,3],sse(h14-hat),atol=.0005,rtol=2e-5),'full error')
                    raw.append(diag.cpu().numpy())
                    if label=='cross_joint':
                        # Exclude a leak from later tokens: perturb every last piece.
                        fake=init.clone();fake[t.arange(len(v)),v.sum(1)-1]+=t.randn_like(init[:,0])
                        _,cf=rollout(net,fake[None],sd)
                        need(t.equal(cf[:,ow[part<v.sum(1)[ow]-1],part[part<v.sum(1)[ow]-1]],seq[:,ow[part<v.sum(1)[ow]-1],part[part<v.sum(1)[ow]-1]]),'future')
                        np.save(d/'prediction.npy',pred.cpu().numpy())
            if not tag and label in ('old','direct'):
                ref=t.tensor(np.load(PRED/('roll_conditional.npy'if label=='old'else 'read0.npy')),device='cuda')
                gap=(ref-pred).abs().max().item()
                print('reference_absmax',label,gap)
                need(gap<1.e-4,'reference')
            if tag and label in ['direct','old','cross_joint','cross_teacher','fixed_joint','ablate']:bridge[label]=distances(pred)
            errs14.append(sse(hat-h14).cpu().numpy())
            results.append(sse((pred-target).view(-1,2,1024)).cpu().numpy())
            if k%4==2 or k==len(labels)-1:log(f'eval {tag} {label}',k+1+batches*len(labels),2*len(labels))
        if tag:np.savez(d/'bridge.npz',**bridge)
        if not tag:np.save(d/'diag.npy',np.stack(raw))
        np.savez(d/(tag+'metric.npz'),v=np.stack(results,2),h=np.stack(errs14,1),owner=ow.cpu().numpy(),part=part.cpu().numpy(),included=mask,labels=labels)
    panel_eval('',rows,full(ENTRY/'h8.npy'),full(TEST/'s12.npy'),full(TEST/'v.npy'),keep,0)
    t.cuda.empty_cache()
    pp=jsonread(PA)
    sel=np.array([not a['train']for a in pp['plants']])
    rr=pp['rows'];pick=sel[np.nonzero(valid(rr))[0]//4]
    def subset(k):
        return t.tensor(un(np.load(CA/(k+'.npy'))[pick]),device='cuda')
    panel_eval('transfer',[r for i,r in enumerate(rr)if sel[i//4]],subset('h8'),subset('h14'),subset('v'),sel,1)
if __name__=='__main__':
    p=initial82(sys.argv[-1]);p.update(phase=4583,parent=PRE82)
    for root in (TR,CA):
        ix=jsonread(root/'index.json');need(ix['state']=='completed','input')
        for f,h in ix['files'].items():check(root/f,h)
    p['design']=dict(protocol=sha(R83/'protocol.md'),train=sha(TR/'index.json'),causal=sha(CA/'index.json'),scope='Serial CUDA free roll B8-13 followed by frozen P4582 continuation, no refitting.')
    for z in Path(__file__).parent.glob('p458[23]_*.py'):p['code'][z.name]=sha(z)
    b.gpu.__globals__['D']=R83;b.gpu(p,evaluate83)
