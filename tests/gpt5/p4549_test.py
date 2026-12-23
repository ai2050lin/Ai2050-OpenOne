"""Intervene on selected list-to-query head outputs without changing other queries or GQA siblings."""
import p4549_base
from p4549_native import *
ARMS=['natural','block','swapQ','swapV','control','roll','rescue','late']
class Probe:
    def __init__(self,data):
        self.keep=data['keep'];self.which=set(self.keep)
        self.frozen=read(D/'freeze/local/freeze.json')['heads']
        self.sites={};self.records={};self.starts={}
        for arm in ARMS[1:]:
            group0={'control':'ctrl','late':'late'}.get(arm,'early')
            for number,(l,h,s) in enumerate(self.frozen[group0]):self.sites.setdefault((arm,l),[]).append((number,h,s))
            self.starts[arm]=min(l for l,h,s in self.frozen[group0])
    def init(self,t,net,hs,mask,rot,pos):
        self.state={};self.pos=pos
        self.buffers={}
        for (arm,l),lst in self.sites.items():
            self.buffers[arm,l]=[t.tensor(x,device='cuda')for x in zip(*lst)]
    def changed(self,t,arm,l,j,idx,out,qk,v):
        i,loc,a,b,allowed=idx;nums,h,s=self.buffers[arm,l]
        jj=i[:,None];z=loc[:,s]
        u=out[jj,h,z].float()
        raw=qk[:,h,s].masked_fill(~allowed[:,0,s],-t.inf)
        p=raw.softmax(-1)
        pa,pb=[p*m[:,0]for m in (a,b)]
        vv=v[:,h].float()
        da,db=[r.sum(2) for r in [pa,pb]]
        tot=da+db
        r=da/tot
        twin=i^1
        half=(r[twin]+r)*.5
        if arm=='swapV':
            delta=((pa+pb)[:,:,:,None]*(vv[i^2]-vv)).sum(2)
        else:
            A=(pa[:,:,:,None]*vv).sum(2)/da[:,:,None]
            B=(pb[:,:,:,None]*vv).sum(2)/db[:,:,None]
            delta=(half-r)[:,:,None]*tot[:,:,None]*(A-B)
            if arm=='swapQ':delta=2*delta
            if arm=='roll':delta=delta.roll(1,-1)
        y=u+delta
        if arm=='rescue':y=(u.double()+delta.double())-delta.double()
        out[jj,h,z]=y.to(out.dtype)
        change=out[jj,h,z].float()-u
        meta=t.stack([da,db,delta.norm(dim=-1),change.norm(dim=-1)],-1)
        self.records[arm,l,j]=meta
    def update(self,t,net,layer,l,j,x,mask,rot,index,out,qk,v):
        if j not in self.which:return
        for arm in ARMS[1:]:
            if l<self.starts[arm]:continue
            edit=(arm,l)in self.sites
            if arm=='rescue' and not edit:continue
            first=l==self.starts[arm]or arm=='rescue'
            a=x if first else self.state[arm,j]
            if edit:
                if first:mix,raw,val=out.clone(),qk,v
                else:mix,_,raw,val=diagnostics(t,net,layer,a,mask,rot,index)
                self.changed(t,arm,l,j,index,mix,raw,val)
                if arm=='rescue':
                    require(t.equal(mix,out),'undo')
                    continue
                state=finish(t,layer,a,mix)
            else:state=oldstep(layer,a,mask,rot)
            self.state[arm,j]=state
    def done(self,t,net,y,log):
        i=t.arange(8,device='cuda');streams=[]
        for j in self.keep:
            loc=self.pos[8*j:8*j+8,-1]
            streams.append(t.stack([y[j*8:j*8+8]if arm in ('natural','rescue')else self.state[arm,j][i,loc] for arm in ARMS],1))
        z=t.cat(streams)
        obs=native_scores(t,net,z,log)
        rr=np.concatenate([read8(t,net,x).cpu().numpy()for x in z.flatten(0,1).split(128)]).reshape(len(z),len(ARMS),11)
        result=np.full((len(z),len(ARMS)-1,8,4),np.nan,dtype=np.float32)
        for (arm,l),ls in self.sites.items():
            d=t.cat([self.records[arm,l,j]for j in self.keep]).cpu().numpy()
            result[:,ARMS.index(arm)-1,[n for n,h,s in ls]]=d
        require(np.isfinite(result).all()and not result[:,5,:,3].any(),'sites')
        return dict(causal=obs,causalRead=rr,dose=result,keep=np.array(self.keep))
def oldstep(layer,x,mask,rot):
    return layer(x,attention_mask=mask,position_embeddings=rot,use_cache=False)
if __name__=='__main__':
    p=protocol('test',dict(SPEC49,cuda=True,arms=ARMS,intervention='At one query per selected head. Recompute QK after each block. Preserve total mass for the two candidates and within-candidate odds. block averages list split for A and B cues, swapQ takes opposite split (candidate keys fixed by causal mask), roll rotates neutral change within head; control same operation on matched heads; swapV replaces only candidate values with mirrored-order values at same position. rescue adds then subtracts same delta before bf16 and verifies head bitwise, reuses exact natural downstream, arithmetic check only. late blocks separately ranked late heads. score native and FP32 last only.'),['native','test'],['roster','discover','freeze'])
    data=cases()['eval']
    gpu(p,collect,data,Probe(data))
