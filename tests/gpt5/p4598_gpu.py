"""Dual frame, fixed question. Each chunk traverses the original FP32 blocks."""
from p4598_fit import *
arms98=['natural','wrong','actual','zero','ampZero','reverse']+methods
def checkseal():
    guard98()
    for s,v in jsonread(D/'seal.json')['inputs'].items():check(ROOT/s,v)
def launch98(tag):
    checkseal();p=initial82(tag)
    need(p['snapshot']==ix['snapshot'] and p['choices']==ix['choices'],'model')
    p.update(phase=4598,parent=prior,seed=4598)
    p['code'].update(jsonread(D97/'cross1/offline_plan.json')['code'])
    for f in ['p4598_panel','p4598_fit','p4598_gpu']:
        p['code'][f+'.py']=sha(Path(__file__).with_name(f+'.py'))
    p['design']=dict(precision='FP32',offline=True,seal=sha(D/'seal.json'),arms=arms98,frames=frames)
    b.gpu.__globals__['D']=D;b.gpu(p,run98)
def valid98(tag):
    checkseal()
    dr=D/tag/'local';p=jsonread(dr.parent/'offline_plan.json');z=jsonread(dr/'index.json')
    need(z['state']=='completed'and p['phase']==4598 and p['parent']==prior and p['snapshot']==ix['snapshot']and p['offline'],'plan')
    need(jsonread(D/'seal.json')['time']<z['start'] and p['design']['arms']==arms98,'sealed')
    check(dr.parent/'offline_plan.json',z['plan']);check(D/'seal.json',p['design']['seal'])
    for k,v in p['code'].items():check(Path(__file__).with_name(k),v)
    for k,v in z['files'].items():check(dr/k,v)
    return dr
def ten98(u):return t.as_tensor(u,device='cuda')
class Run98(Model96):
    def __init__(self,p,d):
        _,old,self.log=b.entry(d)
        self.panel=panel=jsonread(D/'panel.json')
        self.rows=rr=panel['rows'];self.n=n=len(rr)
        self.W=W=max(r['end'] for r in rr)+7
        self.end=ten98([r['end']for r in rr])
        self.I=t.arange(n,device='cuda')
        self.pos=t.arange(W,device='cuda')[None]
        self.name=(self.pos>=5)&(self.pos<self.end[:,None])
        self.at=self.end[:,None]+t.arange(7,device='cuda')
        self.net=net=old.Stream(p['snapshot']);net.net.requires_grad_(False)
        net.net.model.norm.float();self.hues=p['choices']
        self.colors=net.net.lm_head.weight[ten98(sum(self.hues,[]))].float().contiguous()
        net.net.lm_head.to_empty(device='meta')
        ids=ten98([r['inputs'][fr]+[0]*(W-r['end']-7)for fr in range(2)for r in rr])
        self.x=net.net.model.embed_tokens(ids).float()
        net.net.model.embed_tokens.to_empty(device='meta')
        need(np.array_equal(cpu(self.x[:n][self.name]),np.load(D/'embed.npy')),'input')
        self.angle=net.rope(self.x[:1],self.pos)
        R=np.load(D97/'grad1/local/basis.npz')
        self.U=ten98(R['active'][:,:64].copy());self.ctrl=ten98(R['random'][:,:64].copy())
        self.aa,self.hh=[ten98([v[k]for v in panel['main']])for k in 'ab']
        self.a=cat([self.aa,self.hh]);self.h=cat([self.hh,self.aa])
        self.u,self.v,self.w=[ten98([z[k]for z in panel['aliases']])for k in 'atw']
        need((self.end[self.a]==self.end[self.h]).all()and(self.end[self.v]==self.end[self.w]).all(),'length')
        self.ends=cat([self.end[self.a]]*len(arms98)+[self.end[self.w]]*3)
        self.loc=t.arange(len(self.ends),device='cuda')
        self.amp=0.
    def make(self,x,device):
        out=t.empty((len(self.ends),self.W,5120),device=device)
        m=len(self.a);pr=np.load(D/'pred.npz');U=self.U
        for k,arm in enumerate(arms98):
            if arm in methods or arm=='reverse':
                co=t.zeros((self.n,self.W,64),device='cuda')
                co[self.name]=ten98(pr[arm if arm!='reverse'else 'dynamic'])
            for i in range(0,m,32):
                s=self.a[i:i+32];h=self.h[i:i+32]
                A=x[s];B=x[h]
                if arm=='natural':v=A
                elif arm=='wrong':v=B
                elif arm in ['zero','ampZero','actual']:
                    d=((A-B)@U)@U.T
                    if arm=='actual':v=B+d
                    elif arm=='zero':v=A-.5*d
                    else:
                        z=F.normalize(((A-B)@self.ctrl)@self.ctrl.T,dim=-1)*d.norm(dim=-1,keepdim=True)
                        self.amp=max(self.amp,float(abs(z.norm(dim=-1)-d.norm(dim=-1)).max()))
                        v=A-.5*z
                else:v=B+(-1 if arm=='reverse' else 1)*((co[s]-co[h])@U.T)
                out[k*m+i:k*m+i+len(s)].copy_(t.where(self.name[s,:,None],v,A))
        j=m*len(arms98);N=len(self.u)
        # Alias pair matched on length and spelling class. Receiver query is identical for W and T.
        for i in range(0,N,32):
            u,v,w=[z[i:i+32]for z in [self.u,self.v,self.w]]
            delta=((x[v]-x[w])@U)@U.T
            for k,vals in enumerate([x[w],x[w]+delta,x[v]]):
                a=vals.clone()
                a[t.arange(len(w),device='cuda')[:,None],self.at[w]]=x[u[:,None],self.at[u]]
                out[j+k*N+i:j+k*N+i+len(w)].copy_(a)
        return out
@t.inference_mode()
def run98(p,d):
    r=Run98(p,d);x=r.x;n=r.n
    r.log('loaded',1,42);t.cuda.empty_cache()
    errors={};output={}
    for l in range(40):
        if l in (8,14,20):
            h=x[:n][r.name];err=float((h-x[n:][r.name]).abs().max())
            errors['prefix'+str(l)]=err;need(err<.0005,'prefix')
            np.save(d/f'h{l}.npy',cpu(h))
            np.save(d/f'q{l}.npy',cpu(x[t.arange(2*n,device='cuda')[:,None],r.at.repeat(2,1)]))
        if l==20:
            second=r.make(x[n:],'cpu')
            first=r.make(x[:n],'cuda')
            errors['amp']=r.amp;need(r.amp<.0005,'amplitude')
            t.cuda.empty_cache()
        with r.net.block(l)as L:
            L.float().requires_grad_(False);r.step(L,x)
            if l>=20:
                r.step(L,first)
                for host in second.split(384):
                    buf=host.to('cuda');r.step(L,buf);host.copy_(buf);del buf
                if l in (25,31,39):
                    j=t.arange(2*n,device='cuda')
                    full=cpu(r.scores(x[j,r.end.repeat(2)+6])).reshape(2,n,11)
                    results=np.stack([cpu(r.scores(first[r.loc,r.ends+6])),cpu(r.scores(second[t.arange(len(r.ends)),r.ends.cpu()+6].to('cuda')))])
                    stop=len(arms98)*len(r.a)
                    y=results[:,:stop].reshape(2,len(arms98),2,len(r.aa),11).transpose(0,1,3,2,4)
                    alias=results[:,stop:].reshape(2,3,len(r.u),11)
                    chk=float(abs(y[:,0]-full[:,cpu(t.stack([r.aa,r.hh],1))]).max())
                    errors['self'+str(l+1)]=chk
                    need(np.isfinite(results).all() and np.isfinite(full).all()and chk<.0005,'self')
                    output['nat'+str(l+1)]=full;output['cross'+str(l+1)]=y;output['alias'+str(l+1)]=alias
        r.log('B'+str(l),l+2,42)
    np.savez(d/'effects.npz',**output,arms=arms98)
    save(d/'checks.json',errors);print(errors,flush=True);r.log('done',42,42)
if __name__=='__main__':launch98(sys.argv[-1])
