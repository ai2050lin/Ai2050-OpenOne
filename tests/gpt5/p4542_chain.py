"""Restricted B0 confirmation within the already exposed P4542 setting. End point is the late color-score effect."""
from p4542_input import energy,edge8
from p4542_causal import *
MODES='F W pinA pinM pinV restore rotateBack firstV'.split()
SPEC0=dict(arms=MODES,scope='Follow-up to isolate, same subjects and same two edges. Direct answer for a single-block path, distinct from prior group freezing. No new calibration or blind experiment. 1800 s.',
 treatment='As input, except B0 source only. Clamp its attention write or MLP write or V, then release all other source computations through B11. Rescue V clamp with whole donor B0 MLP write, compare to coordinate-rotated restoration delta relative to the actual V-clamp MLP output. FirstV clamps only the earliest different source V across all receivers. Natural Q and K. BF16, preserve true paths for name end and answer edges. F and W reproduce prior outputs. Never treat a donor MLP write as a model-independent retrieval law.',
 test='Strong support for B0 V / MLP as mediator of W if pinV and pinM R upper<.5 and restored R lower>.5, restoration vs rotated control gain lower>.0 on primary both orders and both precisions. Actual post-add MLP write dosage within 5% when norm>1e-6. Other arms descriptive. Record same-color damage. No extrapolation to correct recall.')
def update(t,net,layer,l,x,h,kk,mask,rot,k,ii,first):
    nxt=[];loc=ii[:,None];peer=ii^1;sub=kk[:,:-1];dose=None
    for arm,tag in enumerate(MODES):
        v=x.clone()
        v[loc,kk]=h[:,arm]
        q,ks,vs=net.qkv(layer,v,rot)
        if l==0:
            if arm==0:vv=vs
            if arm in (4,5,6,7):
                vs=vs.clone()
                if arm==7:vs[ii,:,first]=vv[ii,:,first]
                else:vs[loc,:,sub]=vv[loc,:,sub]
        att=layer.self_attn
        out=t.nn.functional.scaled_dot_product_attention(q,ks,vs,attn_mask=mask,scale=att.scaling)
        o=att.o_proj(out.transpose(1,2).contiguous().view(8,64,5120))
        if arm==0:clean_o=o
        if l==0 and arm==2:o[loc,sub]=clean_o[loc,sub]
        y=v+o;z=layer.mlp(layer.post_attention_layernorm(y))
        if l==0:
            if arm==0:clean_m=z
            if arm==1:donor=z[loc,sub]
            if arm==3:z[loc,sub]=clean_m[loc,sub]
            if arm==4:baseline=z[loc,sub]
            if arm in (5,6):
                require(t.equal(z[loc,sub],baseline),'same V clamp before rescue')
                if arm==5:z[loc,sub]=donor
                else:
                    delta=donor.float()-baseline.float()
                    alt=(baseline.float()+t.roll(delta,1,-1)).to(z.dtype)
                    dose=t.stack([sq(delta).sum(1),sq(alt.float()-baseline.float()).sum(1)],1)
                    z[loc,sub]=alt
        nxt.append((y+z)[loc,kk])
    a=t.stack(nxt,1)
    if l<4:a[:,1:,-1]=a[:,:1,-1].clone()
    require(t.equal(a[:,1,:-1],a[peer,0,:-1]),'donor')
    return a,dose
def run(p,d,layout):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout
    t,old,log=engine.gpu_entry(d,seconds=1800);u0=np.r_[u,u[:(-len(u))%8]]
    width=int((diff|same).sum(1).max());require(end.min()>=width,'source span')
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        sub=dict(meta=dict(qid=X['meta']['qid'][u0]))
        hs,pos,mask,rot=prepare(t,net,sub);ii=t.arange(8,device='cuda')
        jobs=t.tensor(j,device='cuda');ends=t.tensor(end,device='cuda');fin=t.cat(pos)[jobs];values={}
        kk=ends[:,None]-t.arange(width,-1,-1,device='cuda')
        dmask,smask=[t.tensor(y,device='cuda').gather(1,kk[:,:-1]) for y in (diff,same)]
        traces=[];doses=[];first=t.tensor(diff.argmax(1),device='cuda');src=D/'causal/local';ref=np.load(src/'causal.npz')
        for l in range(40):
            check_write(d,2*2**30)
            with net.block(l)as layer:
                table=t.cat(hs)
                if l==0:
                    clean=table[jobs[:,None],kk]
                    packed=clean[t.arange(len(jobs),device='cuda')^1,None].repeat(1,8,1,1)
                    packed[:,0]=clean
                    require(t.equal(packed[:,0,-1],packed[:,1,-1]),'same end')
                    names=[v.clone()for v in packed.split(8)]
                    del clean,packed
                if l==12:
                    names=[v[:,:,-1].contiguous() for v in names]
                    z=old.bits(t.cat(names))
                    require(np.array_equal(z[:,:2],np.load(src/'hs12.npy',mmap_mode='r')[:,:2]),'F W hs12')
                    np.save(d/'hs12.npy',z)
                if l==28:final=[x[:,None].repeat(1,8,1)for x in table[jobs,fin].split(8)]
                tr=[]
                for at in range(len(names)):
                    sl=slice(at*8,at*8+8);x=table[jobs[sl]];last=fin[sl];k=ends[sl]
                    if l<12:
                        a=names[at];require(t.equal(a[:,0],x[ii[:,None],kk[sl]]),'native source')
                        tr.append(energy(t,a[:,:,:-1],dmask[sl],smask[sl]))
                        names[at],dose=update(t,net,layer,l,x,a,kk[sl],mask,rot,k,ii,first[sl])
                        if l==0:doses.append(dose.cpu().numpy())
                    elif l<=30:
                        name=names[at]
                        require(t.equal(name[:,0],x[ii,k]),'native name-end')
                        if l in HEAD:
                            val=layer.self_attn.v_proj(layer.input_layernorm(pad(t,name)))[:,:8,128:256].contiguous()
                            values.setdefault(l,[]).append(val)
                        if l<30:names[at]=terminal(t,net,layer,name,x,mask,rot,k,ii,True,-1)[0]
                    if l>=28:
                        if l in HEAD:y=edge8(t,net,layer,final[at],x,mask,rot,last,k,ii,val,l)
                        else:y=terminal(t,net,layer,final[at],x,mask,rot,last,ii,True,-1)[0]
                        final[at]=y
                if l<12:traces.append(t.cat(tr).cpu().numpy())
                del table
                for i,x in enumerate(hs):hs[i]=old.apply(layer,x,mask,rot)
                log('B'+str(l),l+1,41)
        y=t.cat(final);out=old.bits(y)
        require(np.array_equal(out[:,:2],np.load(src/'h40.npy',mmap_mode='r')[:,:2]),'F,W h40')
        np.save(d/'h40.npy',out)
        data=dict(V28=old.bits(t.cat(values[28])),V30=old.bits(t.cat(values[30])),
                 read=read8(t,net,y).cpu().numpy(),native=native_scores(t,net,y,log),
                 raw=raw,ix=ix,traces=np.stack(traces),dose=np.concatenate(doses))
        np.savez(d/'chain.npz',**data)
        for k in ['V28','V30','native']:require(np.array_equal(data[k][:,:2],ref[k][:,:2]),k)
        log('done',41,41)
if __name__=='__main__':
    layout=layout42();p=protocol(sys.argv[1],SPEC0,['input','causal','chain'],['isolate'])
    p.update(rows=layout[1].tolist(),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[2]])),.10))
    require(p['nominal']['pass'],'eligibility')
    gpu(p,run,layout)
