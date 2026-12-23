"""Early mechanism follow-up. Stop at hs16. Sum realized attention and MLP increments separately."""
from p4556_internal import *
KEYS='F first pair01 pair23 tail47 intraWord acrossWord adjacent far uniform keepAttention keepMLP'.split()
def labels(mat):
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    groups=[]
    for i,r in enumerate(mat['rows']):
        name=mat['subjects'][i//4]['names'][1-i%2]
        enc=tok.encode(name,add_special_tokens=False);lo,hi=r['pos'][4:6]
        require(r['ids'][lo:hi+1]==enc.ids,'same pieces')
        c=[len(name[:end].split())for start,end in enc.offsets]
        require(c[0]==1 and c[-1]==len(name.split())and set(c)==set(range(1,c[-1]+1)),'words')
        groups.append([0]*lo+c+[0]*(64-hi-1))
    return np.array(groups)
def blocked(t,k,g,m):
    name=g[:,None,:,None]>0;col=t.arange(64,device='cuda')
    dist=col[:,None]-col[None,:]
    eq=g[:,None,:,None]==g[:,None,None,:]
    link=name&name.transpose(-1,-2)&(dist>0)
    require(t.equal(m&~link,maskset(t,k,m)[1]),'mask')
    return [m,m&~link,*[m&~(link&v) for v in [eq,~eq,dist==1,dist>1]]],link
def attention(t,net,layer,x,rot,mask,flat=None):
    Q,K,V=net.qkv(layer,x,rot)
    a=masked_output(t,layer,Q,K,V,mask)
    if flat is not None:
        weight=((Q.float()@K.float().transpose(2,3))*layer.self_attn.scaling).masked_fill(~mask,-t.inf).softmax(-1)*flat
        avg=weight.sum(-1,keepdim=True)/flat.sum(-1,keepdim=True).clamp_min(1)
        diff=t.where(flat&(flat.sum(-1,keepdim=True)>=2),avg-weight,0.)
        a=(a.float()+diff@V.float()).bfloat16()
    post=x+layer.self_attn.o_proj(a.transpose(1,2).reshape(8,64,5120))
    return post+layer.mlp(layer.post_attention_layernorm(post)),post
def run(p,d):
    t,old,log=entry(d);mat=data()
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        g=labels(mat);state,mask,rot=packed(t,net,old,mat['rows'])
        blocks=[];tokens=t.tensor(g,device='cuda')
        for j,(x,k,_)in enumerate(state):
            masks,link=blocked(t,k,tokens[j*8:j*8+8],mask)
            w=max(z['pos'][6]for z in mat['rows'][8*j:8*j+8])
            blocks.append([[x[:,:w].contiguous()],k,masks,positions(t,k,w),link,None])
        del state
        e=edges(mat);idx=t.tensor(e.T,device='cuda')
        stats=t.empty((len(blocks),8,4),device='cuda')
        count=t.stack([t.stack([(row[4]&~m).sum((1,2,3))for m in row[2][1:]])for row in blocks]).cpu().numpy()
        log('prepared',1,17)
        for l in range(16):
            with net.block(l)as layer:
                for j,row in enumerate(blocks):
                    states,k,ms,slots,link,acc=row
                    w=states[0].shape[1]
                    if l==8:
                        # acc=sum[(post-F_in)-(postCut-C_in)] using realized BF16 residual increments.
                        F,C=states[:2]
                        D=F.float()-C.float();M=D-acc
                        def energy(v):return (v.square().sum(-1)*slots[0]).sum(1)
                        stats[j]=t.stack([energy(acc),energy(M),energy(D),energy(F.float())],1)
                        states.extend([(C.float()+acc).bfloat16(),(F.float()-acc).bfloat16()])
                        row[5]=None
                    nxt=[]
                    for a in range(10 if l<8 else len(KEYS)):
                        prev=0 if l==0 else a
                        x=pad(t,states[prev])
                        if l>=8:y=old.apply(layer,x,mask,rot)
                        elif a in (0,1,9):
                            y,mid=attention(t,net,layer,x,rot,ms[int(a==1)],link if a==9 else None)
                            if a<2:
                                if j==0:require(t.equal(y,old.apply(layer,x,ms[a],rot)),'native')
                                inc=mid[:,:w].float()-states[prev].float()
                                if a==0:row[5]=inc if l==0 else acc+inc
                                else:row[5]-=inc
                        else:
                            mode={2:int(l<2),3:int(2<=l<4),4:int(l>=4),5:2,6:3,7:4,8:5}[a]
                            y=old.apply(layer,x,ms[mode],rot)
                        nxt.append(y[:,:w].contiguous())
                    row[0]=nxt
                log('B'+str(l),l+1,17)
        out=dict(edges=e,stats=stats.cpu().numpy(),removed=count,word=g.astype(np.int8))
        pieces=[]
        for j in range(0,len(KEYS),3):
            part={}
            summaries(t,blocks,idx,part,list(range(j,j+3)),16)
            pieces.append(part)
        for k in ['sim','gram16']:out[k]=np.concatenate([v[k]for v in pieces])
        log('saving',17,17);np.savez(d/'field.npz',**out)
        ref=field('internal')
        for k in ['sim','gram16']:
            require(np.allclose(out[k][:2],ref[k][[0,5]],rtol=0,atol=2.e-5),'replay '+k)
        require(all(np.isfinite(x).all()for x in out.values()),'finite')
if __name__=='__main__':
    design=dict(SPEC,cuda=True,extra="Exploration after observing first eight effect. Only to hs16, F vs remove earlier name keys B0..7 with all other blocks intact. Three subwindows. Within space-separated word vs across, immediately previous piece vs earlier. Not dose matched, record number of removed links. Uniform redistributes native name-earlier mass within those earlier keys only, keeps total, current and prefix untouched. For frozen F and first cuts split h8=initial+sum realized attention+sum realized MLP including rounding. Build two hybrids, C plus natural minus cut attention sum or C plus natural minus cut MLP sum, BF16 at hs8, causal replay B8..15. Account for energy and cancellation. Hybrids do not target MLP independently of attention upstream. Only recognition diagnostic. Use previous F and first as mandatory replay controls within 2e-5.",arms=KEYS)
    gpu(protocol('early',design,['early','internal'],['internal','identify','readout']),run)
