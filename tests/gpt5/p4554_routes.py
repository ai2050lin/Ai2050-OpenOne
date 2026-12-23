"""All-head value paths into the common question after each target; align by offset, not token index."""
from p4554_base import *
from p4553_natural import packed
ARMS='F offName offList offBoth swapName swapList swapShare swapInside swapMid swapOutside'.split()
def intervene(t,net,layer,x,mask,rot,src,arm,ii):
    loc,allow,A,B,C=src
    q,k,v=net.qkv(layer,x,rot)
    clean=masked_output(t,layer,q,k,v,mask)
    # Every actual suffix token has the same offset in the partner. Keep all pre-suffix rows intact.
    view=clean.transpose(1,2)
    current=view[ii[:,None],loc].transpose(1,2).float()
    read=q.transpose(1,2)[ii[:,None],loc].transpose(1,2).float()
    weights=((read@k.float().transpose(2,3))*layer.self_attn.scaling).masked_fill(~allow,-t.inf).softmax(-1)
    def part(span):return (weights*span)@v.float()
    if arm in ('swapShare','swapInside'):
        a,b=part(A),part(B);da=(weights*A).sum(-1,keepdim=True);db=(weights*B).sum(-1,keepdim=True)
        ma=a/da;mb=b/db
        if arm=='swapShare':
            ratio=da/(da+db)
            delta=(ratio[ii^1]-ratio)*(da+db)*(ma-mb)
        else:
            delta=da*(ma[ii^1]-ma)+db*(mb[ii^1]-mb)
    else:
        span={'offName':C,'offList':A|B,'offBoth':A|B|C,'swapName':C}.get(arm,A|B)
        contribution=part(span)
        delta=-contribution if arm.startswith('off')else contribution[ii^1]-contribution
    view[ii[:,None],loc]=(current+delta).transpose(1,2).bfloat16()
    # Raw size of O input perturbation, before rounding, per suffix query and head summed over d.
    return finish(t,layer,x,clean),delta.square().sum((-1,-2))
def collect(p,d):
    t,old,log=entry(d);sel,_,rows=cases54()
    require(all(r['ids'][r['pos'][6]:]==[198,12834,938,22351,1894,25,330]for r in rows),'same suffix')
    require(all(r['ids'][:r['pos'][4]]==rows[i^1]['ids'][:rows[i^1]['pos'][4]] for i,r in enumerate(rows)),'same list')
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        pre,mask,rot=packed(t,net,old,rows);chunks=[]
        col=t.arange(64,device='cuda')[None,None,None,:]
        for x,k,idx in pre:
            loc=k[:,6:7]+t.arange(7,device='cuda')
            cue=(col>=k[:,4,None,None,None])&(col<k[:,6,None,None,None])
            chunks.append((k,(loc,col<=loc[:,None,:,None],idx[2],idx[3],cue),dict.fromkeys(ARMS,x)))
        del pre
        power=t.zeros((40,len(rows),len(ARMS),40),device='cuda')
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,(k,src,state)in enumerate(chunks):
                    for a,(key,s)in enumerate(state.items()):
                        if l<12 and key in ['swapMid','swapOutside']:
                            state[key]=state['F'if key=='swapMid'else 'swapList'];continue
                        x=pad(t,s)
                        if key=='F'or (key=='swapMid'and l>=28)or (key=='swapOutside'and 12<=l<28):
                            y=old.apply(layer,x,mask,rot)
                        else:
                            y,w=intervene(t,net,layer,x,mask,rot,src,key,ii)
                            power[l,j*8:j*8+8,a]=w
                        state[key]=y[:,:s.shape[1]].contiguous()
                if l<12:power[l,:,9]=power[l,:,5]
                log('B'+str(l),l+1,41)
        E=t.cat([t.stack([x[ii,k[:,-1]]for x in state.values()],1)for k,_,state in chunks])
        # Match the 14-condition P4553/edge unembedding layout in every run.
        scores=native_scores(t,net,t.cat([E,E[:,:4]],1),log)
        require(np.array_equal(scores[:,:4],scores[:,10:]),'duplicate control')
        scores=scores[:,:10]
        np.savez(d/'field.npz',sel=np.array(sel),score=scores,power=power.reshape(40,len(sel),2,4,len(ARMS),40).mean(3).cpu().numpy())
        require(np.array_equal(scores[:,0],np.load(SRC53/'edge/local/field.npz')['score'][:,0]),'native logits')
        # Aggregate dose only after all scores. Retain native head identities for follow-up.
        data=dict(sel=np.array(sel),score=scores,power=power.reshape(40,len(sel),2,4,len(ARMS),40).mean(3).cpu().numpy())
        require(all(np.isfinite(x).all()for x in data.values()),'finite')
        log('saving',41,41)
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARMS,method="Each layer all heads; intervene only at 7 aligned post-name positions, holding QK at that layer and all unmentioned value contributions fixed. Drop direct name, list or both contributions before O (not softmax masking); exchange name or list weighted output between targets with identical list, independently for each order. Also swap just the share between list names preserving total and each conditional mean, or exchange conditional means preserving each mass. swapMid and swapOutside exchange full list writes in B12..27 or complement. Causal diagnostic uses paired reads; not a single-query selection algorithm. Perturbation power=sum of squared deltas pre-O, not a matched dose.",
      test="Primary: is direct list content needed? Relative error of centered A-B scores vs no difference and of paired list-induced movement (historical minus current) vs zero. Report per-form stability, changed answers and same color. For strong identity-selection role require share swap causes >50% of swapList squared shift lower CI on both lists and reliable harm to naturally correct cross-color behavior. Compare same cue-length subset; verify native F. All contrasts exploratory, unequal magnitudes and compensation possible.")
    gpu(protocol('routes',spec,['routes']),collect)
