"""P4502. Separate keys and values and check single and leave-one-out effects in B23-27."""
from p4502_base import *
import p4502_network as nw,p4502_windows as win
ROOT=BASE/'keys';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='9a60f8a415b81095e1a823f720d8d29081f2677c235c16f678e9df18c35ca790'
CORE='51a12bb8ba678e90bbeeb71d4ed622dd020542927d0c678ef53286801e9ca0f2'
LAYERS=list(range(23,28))
SWITCHES=[[[],[]],[LAYERS,LAYERS],[LAYERS,[]],[[],LAYERS]]
for l in LAYERS:
    others=[k for k in LAYERS if k!=l]
    SWITCHES.extend([[[l],[l]],[others,others]])
ANCHORS=[(0,'base'),(14,'truePart')]
def prior():
    prior02();checkmod(win,PAR)
    need(file_sha(BASE/'audit.json')==CORE and read(BASE/'audit.json')['script']==file_sha(HERE/'p4502_verify.py'),'review')
def design():
    return plan02(__file__,'keys','B23–27 的前文键值分离、单层切换及留一检验',
     '在 B23–27 交换导致的响应中，前文 V 能比只改变 K 更好地恢复花果差与同属双差。检验任一单层能否同时充分且有独立增量。',
     'B0–22 固定原题，B23–27 跨部位独立换非末位的 K、V，或只换一层、只保留一层。B28 后固定原前文及双头对原值。只用实测共用 D。',
     'Exposed conditional follow-up. Target d(none)-d(all) on true pooled effect, within part and double. Use '
     'K-only, V-only and two-way average marginals. For V (or K) require R>.50 signed lower>.5 and '
     'R gain .10 lower>0 over counterpart both alone and average. Single layer must R>.50 and signed lower>.5 '
     'both alone and when added last. All conditions both frames, both precisions, ten and eleven. Match '
     'natural and selected window first15 native exactly, tail max <1e-4. 4000 family draws seed4475. '
     'CUDA2700s 72MiB. Context changes propagate to later terminal queries, not a fixed-attention V projection.',
     dict(parent=PAR,core=CORE,switches=SWITCHES),['p4502_network.py','p4502_routes.py','p4502_warning.py',
     'p4502_channel.py','p4502_windows.py','p4502_verify.py'],True)
@threadpool_limits.wrap(limits=3)
def trace(D,q,arms,anchors):
    rows=testrows(q);L=14
    need(len(arms)==28 and origins(q)==dict(samePosition=N,sameLast=N),'grid')
    t,old,log=live.runner(D)
    def vector(xs):return t.tensor(xs,device='cuda',dtype=t.long)
    def donor(idx):return t.arange(8,device='cuda')[None,:]^(idx[:,None]*4)
    A=vector([mix.idx(a[0]) for a in arms])
    idP=donor(vector([0]*28))
    def selectors(l,side):
        return vector([int(l in switches[side]) for switches in SWITCHES]) if l<28 else vector([0]*28)
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[]

        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
            need(all(t.equal(v[:4],v[4:]) for v in (mask,*rot)),'position or mask')

        for l in range(40):
            if l==28:
                L=28
                ends=[x.repeat(2,1,1) for x in ends]
                X=t.cat(ends,1).transpose(0,1).float().contiguous()
            live.disk(D);cache=[];unit=[];C=selectors(l,0)
            idK=donor(C);idV=donor(selectors(l,1))
            with net.block(l) as layer:
                att=layer.self_attn;ml=layer.mlp
                if l<23:
                    for j,(mask,rot) in enumerate(meta):
                        states[j]=old.apply(layer,states[j],mask,rot)
                        if l==22:ends.append(states[j][:,-1].unsqueeze(0).expand(L,-1,-1).contiguous())
                    if l%4==3 or l==22:log('B'+str(l),l+1,41)
                    continue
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
                        def kv(z,y,idC):
                            buf=z[idC[cut]].contiguous()
                            buf[:,:,:,-1]=y[cut];return buf
                        a=kv(K,k1,idK);v=kv(V,v1,idV)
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
    save99(D,q,PAR);trace(D,q,[(a,) for _,a in ANCHORS for _ in SWITCHES],ANCHORS)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw,err=nw.compare(D,ANCHORS);rep=dict(anchor=err);tab=[];out=[]
    log=cpu_log(D) if first else lambda *a:None
    for im,mode in enumerate(['native','tail32','unit']):
        def get(d):return f64(np.load(d/'unit.npy'))[:,:,None] if mode=='unit' else np.load(d/'scores.npz')[mode]
        x=get(D);old=get(win.D)
        for i,j in [(0,0),(1,4),(14,8),(15,12)]:
            y=x[:,i,:15];z=old[:,j,:15]
            need(np.max(abs(y-z))<1.e-4 if mode=='tail32' else np.array_equal(y,z),'match window')
        for space,v in ([('z',x)] if mode=='unit' else [('ten',ten(center(x))),('eleven',center(x))]):
            F=v[:,:14]-v[:,14:]
            for j,fr in enumerate(FRAMES):
                for tag in ['part','double']:
                    block='_'.join([mode,space,fr,tag]);r=rep[block]={}
                    a=np.moveaxis(segment(F,j,tag),-2,1)
                    t=a[:,0]-a[:,1]
                    def term(j,k):return a[:,0]-a[:,j],a[:,k]-a[:,1]
                    for name,i,k in [('K',2,3),('V',3,2)]+[('B'+str(l),4+2*h,5+2*h) for h,l in enumerate(LAYERS)]:
                        u,w=term(i,k);r[name]={}
                        for key,y in [('alone',u),('last',w),('mean',(u+w)/2)]:
                            control=(a[:,0]-a[:,k] if key=='alone' else t-y) if name in ['K','V'] else np.zeros_like(t)
                            z=r[name][key]=fit01(q,t,y,control)
                            z['qualified']=bool(z['R'][0]>.5 and z['signed'][1]>.5 and
                                  (name.startswith('B') or (z['gain'][0]>=.10 and z['gain'][1]>0)))
                            out.append(dict(target=block,arm=name,condition=key,R=z['R'][0],signed=z['signed'][0],passed=z['qualified']))
        log(mode,im+1,3)
    tops=raw['native'][:,:,:11].argmax(-1)
    for i,r in enumerate(testrows(q)):
        tab.append(dict(case=r['case_id'],noun=r['noun'],**{a+str(b):q['design']['colors'][tops[i,j+b]] for j,a in ANCHORS for b in range(14)}))
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
