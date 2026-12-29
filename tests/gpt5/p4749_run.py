"""P4749. Single-position native replay with independent prefix edges, fixed recipient entry."""
from p4747_run import *
from p4749_panel import *
from p4749_predict import predict
from p4747_run import shallow
alias=['trueN','otherN','trueR','otherR','trueBoth','otherBoth','random','reverse','trueKown','otherKown']
class Rejoin:
    def __init__(self,data,pos):self.data=data;self.pos=pos
    def update(self,k,v,*args,**kwargs):
        for z,y in zip(self.data,(k,v)):z[ar(len(k)),:,self.pos,:]=y[:,:,0]
        return self.data

def replay(b,good,bad,st,p,N,T,align,report):
    arms=len(st);index=ar(arms);bits=t.cat([index[:1]+15,index[1:17]-1,index[17:]*0])
    bits[25:]=5
    for lo in range(0,len(p),32):
        sl=slice(lo,lo+32);m=len(p[sl]);pos=p[sl].repeat(arms)
        v=st[:,sl];x=v.reshape(-1,1,s.H);data=[]
        for h,(f,z)in enumerate(zip(good,bad)):
            a=N[sl,None,:,None];c=T[sl,None,:,None]
            use=(((bits>>h)&1).bool()[:,None,None,None,None]&a)|(((bits>>(2+h))&1).bool()[:,None,None,None,None]&c)
            y=t.where(use,f[sl],z[sl])
            if h==1 and arms>17:
                delta=f[sl]-z[sl];ix=ar(m)
                def norm(d):return d.flatten(1).norm(dim=1)[:,None,None,None]
                def shift(mask):
                    length=norm(delta*mask)
                    prop=[]
                    for u,flip in enumerate((1,3,0)):
                        d=delta[ix^flip].gather(2,align[u][sl,None,:,None].expand_as(delta)) if flip else t.randn_like(delta)
                        d=d*mask
                        prop.append(d*(length/norm(d).clamp_min(1e-12)))
                    return prop
                n,o,r=shift(a);t1,t2,r2=shift(c)
                for num,d in enumerate([n,o,t1,t2,n+t1,o+t2,r+r2,-n-t1,n+t1,o+t2],17):y[num]+=d
                vals=[]
                for mask,groups in [(a,[17,18,21,22,23,24,25,26]),(c,[19,20,21,22,23,24,25,26])]:
                    val=norm(mask*delta)
                    vals.append(t.stack([val.flatten()]+[norm((y[l]-z[sl])*mask).flatten()for l in groups]))
                report.append(t.stack(vals))
            data.append(y.flatten(0,1))
        mask=(ar(s.W)[None]<=pos[:,None])[:,None,None]
        rot=tuple(q[0,pos][:,None]for q in s.rot)
        result=b(x,position_embeddings=rot,past_key_values=Rejoin(tuple(data),pos),attention_mask=mask,use_cache=False)[:,0]
        v.copy_(result.view_as(v))

def transport(rows,flip):
    mapped=[]
    for i,r in enumerate(rows):
        dest=list(range(s.W));d=rows[i^flip]
        for j,w in enumerate(r['N']):
            dest[w]=d['N'][round(j*(len(d['N'])-1)/(len(r['N'])-1))]
        for w,z in zip(r['R'],d['R']):dest[w]=z
        assert len(r['R'])==len(d['R'])and d['gold']==r['gold'] and d['form']!=r['form']
        mapped.append(dest)
    return gpu(mapped)

def one(doc,part):
    rows=doc[part];test=part=='test';start=min(windows[s.tag][0]);depth=doc['model']['blocks']
    x,p=runner.inputs([r['ids']for r in rows]);u=x.clone();ii=ar(len(rows))
    mask,tail=[gpu([[j in r[l] for j in range(s.W)]for r in rows]) for l in ('N','R')]
    align=[transport(rows,i)for i in (1,3)]if test else []
    acc=t.zeros_like(x[:,0]);diag=[];null=t.full_like(ii,-1)
    em=cpu(features(x,p,rows)[0]);audit={};errors=[];cost=[];prefix=[]
    for j in range(depth):
        if j==8:
            u=t.where(mask[:,:,None],u,x);del acc
            audit['mask']=max(diag);assert max(diag)<.01
            feat=[em,*cpu(features(x,p,rows)),np.array([[len(r['N'])]for r in rows],float)]
            np.savez(s.out/(part+'Early.npz'),*feat)
            if test:
                with np.load(s.out/'trainEarly.npz')as fit:
                    preds=predict([fit[k]for k in fit.files],feat,np.load(s.out/'train.npz')['logits'])
                np.savez(s.out/'forecast.npz',**preds)
                write(s.out/'prediction.json',dict(when=time.strftime('%F %T'),boundary='before test B8',sha=sha(s.out/'forecast.npz'),train=sha(s.out/'train.npz')))
            del feat,em
        with s.layers(j) as (b,):
            if j<8:shallow(b,x,u,mask,acc,None,null,None,diag)
            elif j<start:advance(b,x);advance(b,u)
            else:
                if j==start:
                    st=u[ii,p][None].repeat(27 if test else 17,1,1);st[0]=x[ii,p]
                _,_,good=natural(b,x,p,ii>=0,True);_,_,bad=natural(b,u,p,ii>=0,True)
                pre=~(mask|tail)&(ar(s.W)[None]<p[:,None])
                prefix.append(max(float(((f-z)*pre[:,None,:,None]).abs().max())for f,z in zip(good,bad)))
                report=[]
                replay(b,good,bad,st,p,mask,tail,align,report)
                del good,bad
                if test:cost.append(cpu(t.cat(report,-1)))
                errors.extend([measure(st[0],x[ii,p]),measure(st[1],u[ii,p])])
        log(part+' B'+str(j),(31 if test else 0)+int((66 if test else 29)*(j+1)/depth))
    audit.update(prefix=max(prefix),replay=max(errors),logits=measure(last_score(st[:2]),last_score(t.stack([x[ii,p],u[ii,p]]))))
    if test:
        lengths=np.stack(cost);save('energy',lengths=lengths)
        audit['energy']=float(np.max(abs(lengths[:,:,1:]-lengths[:,:,:1])/np.maximum(1e-5,lengths[:,:,:1])))
    write(s.out/(part+'Audit.json'),audit)
    assert max(audit.values())<.01 and audit.get('energy',0)<.001,audit
    del x,u
    t.cuda.empty_cache();record(st,part)
    log(part+' scored',99 if test else 30)
@t.no_grad()
def run(doc):
    write(s.out/'arms.json',['natural']+list(range(16))+alias)
    for part in ['train','test']:
        one(doc,part);gc.collect();t.cuda.empty_cache()
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4749);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4749,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            run(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:go(sys.argv[1])
