"""P4502. Intervene on attention to nonterminal positions in three early ranges."""
from p4502_base import *
import p4502_network as nw,p4502_channel as ch,p4502_routes as rt
ROOT=BASE/'windows';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='341ef135ab1dd22fa03bd29aac98b173959c133cb77f8fbf365626c73a350e54'
WINDOWS=[list(range(12)),list(range(12,23)),list(range(23,28))]
LABELS=['B0-11','B12-22','B23-27','joint']
def prior():ch.prior();checkmod(ch,PAR)
def design():
    return plan02(__file__,'windows','把 B28 入口部位差拆成三段末位读前文的交叉干预',
       'B12–22 名称前馈方向的强效是否对应同一段末位重读的主导作用。备择为更早或更晚传入或三段协同。',
       '沿 P4501 的旧截面，B0–11、12–22、23–27 分开将末位可见的前文 K 和 V 切到另一部位。B28 及以后保留原题的前文与头对基线。每层核首尾两种状态。',
       'Exposed. First 28 blocks, same final token, positions and mask. Each of 8 switches plus base, true and '
       'predicted pooled decrement. Target=(d000-d111)/2 for part and double at fixed late prefix and pins, '
       'd is contrast in treated effect. Odd Walsh main effects plus triple, also report conditional switch. '
       'Dominant requires signed lower>.5, R>.10 and gain>=.05 lower>0 over all other terms on 10 and 11, '
       'both contrasts, frames, precisions and sources. Verify natural and B28-entry-switched anchors first15 '
       'exact native and <1e-4 FP32. 4000 family draws seed4475. CUDA2700s 72MiB. No independent confirmation.',
       dict(parent=PAR,windows=WINDOWS,sources=rt.SOURCES),['p4502_network.py','p4502_warning.py','p4502_routes.py','p4502_channel.py'],True)
@threadpool_limits.wrap(limits=3)
def trace(D,q,windows,arms,anchors):
    rows=testrows(q);L=8
    need(len(arms)==24 and len(windows)==3 and sum(windows,[])==list(range(28)) and origins(q)==dict(samePosition=N,sameLast=N),'grid')
    t,old,log=live.runner(D)
    def vector(xs):return t.tensor(xs,device='cuda',dtype=t.long)
    def donor(idx):return t.arange(8,device='cuda')[None,:]^(idx[:,None]*4)
    A=vector([mix.idx(a[0]) for a in arms])
    idP=donor(vector([0]*24))
    def which(l):
        if l>=28:return vector([0]*24)
        bit=next(i for i,v in enumerate(windows) if l in v)
        return vector([(b>>bit)&1 for b in range(8)])
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[]

        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
            need(all(t.equal(v[:4],v[4:]) for v in (mask,*rot)),'position or mask')
            ends.append(x[:,-1].unsqueeze(0).expand(8,-1,-1).contiguous())
        for l in range(40):
            if l==28:
                L=24
                ends=[x.repeat(3,1,1) for x in ends]
                X=t.cat(ends,1).transpose(0,1).float().contiguous()
            live.disk(D);cache=[];unit=[];C=which(l)
            idC=donor(C)
            with net.block(l) as layer:
                att=layer.self_attn;ml=layer.mlp
                if l in HEAD:
                    saved=t.tensor(np.load(mix.D/f'pin{l}.npy'),device='cuda').view(t.bfloat16)
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    Y=ends[j]
                    Q,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y):
                            buf=z[idC[cut]].contiguous()
                            buf[:,:,:,-1]=y[cut];return buf
                        a=kv(K,k1);v=kv(V,v1)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        h=HEAD[l]*128
                        pair=heads[0,:,h:h+256].clone()
                        need(t.equal(pair[:,:128],saved[ix,0]),'same head')
                        pin=pair[idP]
                        pin[:,:,:128]=saved[ix][idP,A[:,None]]
                        heads[:,:,h:h+256]=pin
                        pin=pin.transpose(0,1).contiguous()
                    else:pin=None
                    if l>=28:cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin))
                    pre0=pack(Y)+att.o_proj(pack(heads));mid=layer.post_attention_layernorm(pre0)
                    if l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        unit.append(z[:,:L,9998].contiguous());M=ml.down_proj(z)
                        del z
                    else:M=ml(mid)
                    ends[j]=unpack(pre0+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'natural replay')
                    if l<28:need(t.equal(ends[j][7],states[j][:,-1].roll(4,0)),'matched swapped state')
                if l<28:
                    log('B'+str(l),l+1,41)
                    continue
                if l==34:
                    unit0=old.bits(t.cat(unit));np.save(D/'unit.npy',unit0)
                    for a,b in anchors:
                        need(np.array_equal(unit0[:,a],np.load(mix.D/'unit.npy')[:,mix.idx(b)]),'unit')
                native=t.cat(ends,1).transpose(0,1)
                # net.block discards each layer after this iteration. No disk weight change.
                X=nw.extend(t,net,layer.float(),X,meta,cache,l,L,C,None)
                need(t.isfinite(X).all(),'finite')
                cache.clear();log('B'+str(l),l+1,41)
        raw=live.base.util.logits(t,net,native.contiguous())
        ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
        weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
        def readout(v):
            z=norm(v.float())@weights.T
            return t.stack([r.logsumexp(-1) for r in z.split(sizes,-1)],-1).cpu().numpy()
        np.savez(D/'scores.npz',native=raw,tail32=readout(X))
        log('done',41,41)



def run(q,s):
    save99(D,q,PAR)
    trace(D,q,WINDOWS,rt.ARMS,rt.ANCHORS)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw,err=nw.compare(D,rt.ANCHORS)
    rep=dict(anchor=err);tab=[];out=[]
    log=cpu_log(D) if first else lambda *a:None
    for im,mode in enumerate(['native','tail32','unit']):
        def arrays(root):
            return f64(np.load(root/'unit.npy'))[:,:,None] if mode=='unit' else np.load(root/'scores.npz')[mode]
        x=arrays(D);ref=arrays(rt.D)
        for i,_ in rt.ANCHORS:
            for j in range(2):
                y=x[:,i+7*j,:15];z=ref[:,i+j,:15]
                need(np.max(abs(y-z))<1e-4 if mode=='tail32' else np.array_equal(y,z),'endpoints')
        for space,v in ([('z',x)] if mode=='unit' else [('ten',ten(center(x))),('eleven',center(x))]):
            for start,a in rt.ANCHORS[1:]:
                F=v[:,:8]-v[:,start:start+8]
                for j,fr in enumerate(FRAMES):
                    for tag in ['part','double']:
                        target='_'.join([mode,a,space,fr,tag])
                        u=np.moveaxis(segment(F,j,tag),-2,1)
                        t=(u[:,0]-u[:,7])/2
                        p=dict(zip(LABELS,rt.decompose(u).values()))
                        need(np.max(abs(sum(p.values())-t))<1.e-5,'partition')
                        r=rep[target]=rt.fits(q,t,p)
                        for k,b in zip(LABELS,[1,2,4]):
                            r[k]['alone']=fit01(q,t,(u[:,0]-u[:,b])/2,np.zeros_like(t))['signed']
                            r[k]['last']=fit01(q,t,(u[:,7^b]-u[:,7])/2,np.zeros_like(t))['signed']
                        for k,w in r.items():out.append(dict(target=target,arm=k,R=w['R'][0],signed=w['signed'][0],passed=w['dominant']))
        log(mode,im+1,3)
    tops=raw['native'][:,:,:11].argmax(-1)
    for i,r in enumerate(testrows(q)):
        tab.append(dict(case=r['case_id'],noun=r['noun'],**{a+str(b):q['design']['colors'][tops[i,j+b]] for j,a in rt.ANCHORS for b in range(8)}))
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
