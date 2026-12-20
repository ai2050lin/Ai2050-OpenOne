"""P4469: cache natural prefixes, pack independent final positions for matrix products only.
Attention always uses the whole 64 x 64 masked SDPA with fixed natural prefix K,V.
Every block is checked against two ordinary, unsliced native forward paths.
"""
import time, ctypes as ct, uuid
from p4469_path import (np,need,parent,save,read,check_write,D,ARMS,NAMES,old_values,digest)
def memory():
    # Per-process WDDM non-local usage on the NVIDIA adapter (IDXGIAdapter3).
    def guid(s):return (ct.c_ubyte*16).from_buffer_copy(uuid.UUID(s).bytes_le)
    ptr=ct.c_void_p;uint=ct.c_uint
    def invoke(p,k,args,*xs):
        fn=ct.cast(p,ct.POINTER(ct.POINTER(ptr))).contents[k]
        return ct.WINFUNCTYPE(ct.c_long,ptr,*args)(fn)(p,*xs)
    factory=ptr();adapter=ptr();iface=ptr()
    try:
        dxgi=ct.WinDLL('dxgi')
        if dxgi.CreateDXGIFactory1(guid('770aae78-f26f-4dba-a829-253c83d1b387'),ct.byref(factory)):return None
        if invoke(factory,12,[uint,ptr],0,ct.byref(adapter)):return None
        desc=(ct.c_byte*512)()
        if invoke(adapter,10,[ptr],desc) or ct.c_uint.from_buffer(desc,256).value!=0x10de:return None
        if invoke(adapter,0,[ptr,ptr],guid('645967a4-1392-4310-a798-8053ce3e93fd'),ct.byref(iface)):return None
        info=(ct.c_uint64*4)()
        if invoke(iface,14,[uint,uint,ptr],0,1,info):return None
        return round(info[1]/2**20,2)
    finally:
        for p in [iface,adapter,factory]:
            if p:invoke(p,2,[])
def regions(rows):
    pos=np.arange(64)[None,:]
    offsets=np.array([64-len(v['ids']) for v in rows])[:,None]
    valid=(pos>=offsets)&(pos<63)
    zones={'all':valid,'prior':pos<0}
    for key,label in [('N','noun'),('P','part')]:
        zones[label]=np.array([np.isin(pos[0]-a,v['spans'][key]) for v,a in zip(rows,offsets)])
    zones['other']=valid & ~zones['noun']
    zones['suffix']=valid & (pos>np.array([v['spans']['N'][-1] for v in rows])[:,None]+offsets)& ~zones['part']
    zones['prior']=valid & (pos<np.array([v['spans']['N'][0] for v in rows])[:,None]+offsets)
    zones['matched']=np.zeros_like(valid)
    for i in range(0,len(rows),2):
        cand=sorted(np.flatnonzero(zones['other'][i]),key=lambda j:digest([4469,i,int(j)]))
        zones['matched'][i:i+2,cand[:int(zones['noun'][i].sum())]]=True
    need(all(np.array_equal(z[::2],z[1::2]) for z in zones.values()),'mask alignment')
    return zones
def run(q,s):
    import torch as t
    import p4440_order as old
    from p4466_address import loggers
    old.shared=memory
    log=loggers(D,2700);old.log=log;t.manual_seed(4440)
    need(min(parent.ram())>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'quota')
    rt=read(D/'runtime.json');rt.update(seed=4440,shared='IDXGIAdapter3 non-local bytes / 2**20; null if unavailable');save(D/'runtime.json',rt)
    save(D/'questions.json',q)
    rows=q['cases'];n=len(rows);M=len(ARMS)
    need(n%8==0 and M<=64,'shape')
    zones=regions(rows);np.savez(D/'zones.npz',**zones)
    device='cuda'
    flip=t.arange(8,device=device)^1
    grp=t.arange(8,device=device)[None,None,:,None,None]
    groups=t.tensor([int(a[4]) if a[4].isdigit() else -1 for a in ARMS],device=device)[:,None,None,None,None]
    include=(groups<0)|(grp==groups)
    zone_stack=t.from_numpy(np.stack([zones['all' if a[4].isdigit() else a[4]] for a in ARMS])).cuda()
    def write(k,a):np.save(D/(k+'.npy'),old.bits(a))
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-M))
    def unpack(x):return x[:,:M].transpose(0,1)
    def donor(X):return X.index_select(0,flip)
    def cells(net,layer,idx,h,mask,rot,Y,active):
        # Y[arm,row,hid] is the incoming final-position residual.
        a=layer.self_attn
        Q,K,V=net.qkv(layer,h,rot)
        angles=tuple(j[:,-1:].expand(-1,64,-1) for j in rot)
        q1,k1,v1=net.qkv(layer,pack(Y),angles)
        def pick(x):return x[:,:,:M,:].permute(2,0,1,3)
        q1,k1,v1=map(pick,(q1,k1,v1))
        natural=(q1[0]==Q[:,:,-1]).all()&(k1[0]==K[:,:,-1]).all()&(v1[0]==V[:,:,-1]).all()
        if idx==25:
            for key,v in [('query',Q[:,:,-1]),('keys',K[:,::5]),('values',V[:,::5])]:cache[key].append(old.bits(v))
        # Use compact GQA for the substitution and identical head expansion for SDPA.
        def select(x,last,change):
            x=x[:,::5].contiguous()
            v=t.where(change,donor(x)[None],x[None])
            v[:,:,:,-1]=last[:,:,::5]
            return v
        switches=zone_stack[:,offset:offset+8,None,:,None]&include
        ks=select(K,k1,switches & active[0])
        vs=select(V,v1,switches & active[1])
        outs=[]
        for beg in range(0,M,8):
            end=min(M,beg+8);b=end-beg
            def repeat(v):return v[beg:end].flatten(0,1).repeat_interleave(5,1)
            query=q1[beg:end].flatten(0,1)[:,:,None,:].expand(-1,-1,64,-1).contiguous()
            res=t.nn.functional.scaled_dot_product_attention(query,repeat(ks),repeat(vs),attn_mask=mask.repeat(b,1,1,1),
                dropout_p=0.,scale=a.scaling,is_causal=False)
            outs.append(res[:,:,-1].reshape(b,8,5120).contiguous())
        heads=t.cat(outs)
        if idx==25:cache['heads'].append(old.bits(heads[:2].transpose(0,1)))
        R=pack(Y)+a.o_proj(pack(heads))
        if idx!=34:return unpack(R+layer.mlp(layer.post_attention_layernorm(R))),natural
        m=layer.mlp
        X=layer.post_attention_layernorm(R)
        g=m.gate_proj(X);up=m.up_proj(X);act=m.act_fn(g);z=act*up
        for key,v in [('g',g),('up',up),('silu',act),('pre',z)]:
            cache[key].append(old.bits(v[:,:M,9997:9999]))
        for col,a1,a2 in [(9998,'clamp','inject'),(9997,'clampAlt','injectAlt')]:
            z[:,NAMES.index(a1),col]=z[:,0,col]
            z[:,NAMES.index(a2),col]=z[:,1,col]
        cache['written'].append(old.bits(z[:,:M,9997:9999]))
        return unpack(R+m.down_proj(z)),natural
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        need(net.G==5 and net.H==40,'GQA')
        inputs=[old.inputs(net,rows[i:i+8]) for i in range(0,n,8)]
        hs=[x[0] for x in inputs];meta=[x[1:] for x in inputs];del inputs
        ar=t.arange(8,device=device)[:,None]
        checks=[]
        def verify(l):
            observed=t.cat([x[ar,pos] for x,(_,_,pos) in zip(hs,meta,strict=True)])
            need(np.array_equal(old.bits(observed),old_values(rows,'hs%02d'%l)),'natural hs'+str(l))
            checks.append(True)
        verify(0)
        for l in range(25):
            with net.block(l) as layer:hs=[old.apply(layer,x,mask,rot) for x,(mask,rot,_) in zip(hs,meta,strict=True)]
            verify(l+1)
            if l%4==3:log('prefix',l+1,165)
        write('prefix25',t.cat(hs))
        log('prefix',25,165)
        ends=[x[:,-1].clone()[None].expand(M,-1,-1) for x in hs]
        for l in range(25,40):
            cache={k:[] for k in ['query','keys','values','heads','g','up','silu','pre','written']}
            active=t.tensor([[start<=l<=end and side in which for _,start,end,which,_ in ARMS] for side in 'kv'],
                device=device)[:,:,None,None,None,None]
            ok=[]
            with net.block(l) as layer:
                for j,(mask,rot,_) in enumerate(meta):
                    offset=8*j;h=hs[j];Y=ends[j]
                    cross=donor(h);cross[:,-1]=Y[1]
                    expect=old.apply(layer,cross,mask,rot)
                    hs[j]=old.apply(layer,h,mask,rot)
                    T,clean=cells(net,layer,l,h,mask,rot,Y,active)
                    proof=t.stack([clean,(T[0]==hs[j][:,-1]).all(),(T[1]==expect[:,-1]).all(),
                             (T[0]==T[2]).all(),(donor(hs[j])[:,:-1]==expect[:,:-1]).all()])
                    if j==0:need(bool(proof.all()),'first batch '+str(l)+' '+str(proof.tolist()))
                    ok.append(proof)
                    ends[j]=T.contiguous()
                    if j==len(meta)//2:log('half_B'+str(l),25+(l-25)*9+4,165)
            need(t.stack(ok).all().item(),'layer '+str(l))
            verify(l+1)
            for k,v in cache.items():
                if v:np.save(D/(k+'.npy'),np.concatenate(v))
            write('last'+str(l+1),t.cat(ends,1).transpose(0,1))
            log('B'+str(l),25+(l-24)*9,165)
        save(D/'checks.json',checks)
        orig=old_values(rows,'logits')
        choices=q['design']['choices']
        out=[];raw=[]
        for j,h in enumerate(t.cat(ends,1)):
            items=[];tokens=[]
            for i,x in enumerate(h.split(64)):
                z=net.logits(t.nn.functional.pad(x,(0,0,0,64-len(x))))[:len(x)]
                if j==0:need(np.array_equal(old.bits(z),orig[i*64:i*64+64]),'vocabulary')
                v=z.float()
                top,ids=v.topk(2,1)
                hue=t.stack([t.logsumexp(v[:,g],1) for g in choices],1)
                items.append(t.cat([hue,ids,top,t.logsumexp(v,1,keepdim=True)],1))
                tokens.append(z[:,sum(choices,[])])
            out.append(t.cat(items).cpu().numpy());raw.append(old.bits(t.cat(tokens)))
            if j%15==14:log('vocab'+str(j+1),161+j//15,165)
        np.save(D/'scores.npy',np.stack(out,1));np.save(D/'tokens.npy',np.stack(raw,1))
        log('done',165,165)
