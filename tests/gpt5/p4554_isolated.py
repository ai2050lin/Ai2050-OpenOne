"""Repeat acquisition with matched lm_head batch shape plus a same-state numerical control."""
from p4554_suffix import *
def collect(p,d):
    t,old,log=entry(d);keep,bank=select54()
    groups=groups54(bank)
    rows=docs54()['alone'];indices=(np.array(keep)[:,None]*6+np.arange(6)).ravel()
    sample=[rows[i] for i in indices];require(len(sample)%8==0,'batch')
    for r in sample:
        loc=r['pos']
        require(r['ids'][loc[6]]==198 and r['ids'][loc[7]-2:]==[1894,25,330],'common anchor')
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        pre,mask,rot=packed(t,net,old,sample);chunks=[]
        pos=t.arange(64,device='cuda')[None,None,:,None]
        for x,k,_ in pre:
            block=make(t,mask,k)[0]['cueOff']
            ban=(pos>=k[:,4,None,None,None])&(pos<k[:,6,None,None,None])
            tail=pos>=k[:,6,None,None,None]
            require(t.equal(block,mask&~(tail&ban.transpose(-2,-1))),'suffix mask')
            chunks.append((k,block,ban,tail,dict.fromkeys(WINDOWS,x)))
        del pre
        gram=[];log('prepared',1,41)
        for l in range(40):
            # Share a stream only while its entire visibility history is identical.
            histories={};aliases={}
            for arm in WINDOWS:
                if arm=='vOff':continue
                pattern=tuple(visible(arm,j)for j in range(l+1))
                aliases[arm]=histories.setdefault(pattern,arm)
            with net.block(l)as layer:
                for k,m,ban,tail,state in chunks:
                    for arm,s in state.items():
                        if arm!='vOff'and aliases[arm]!=arm:
                            state[arm]=state[aliases[arm]];continue
                        x=pad(t,s)
                        if arm=='vOff':y=voff(t,net,layer,x,mask,rot,ban,tail)
                        else:y=old.apply(layer,x,mask if visible(arm,l)else m,rot)
                        state[arm]=y[:,:s.shape[1]].contiguous()
                if l+1 in POINTS:gram.append(grams(t,chunks,groups,ii))
                log('B'+str(l),l+1,41)
        E=t.cat([t.stack([x[ii,k[:,-1]]for x in state.values()],1)for k,_,_,_,state in chunks])
        wide=native_scores(t,net,E,log)
        scores=np.stack([native_scores(t,net,x.contiguous()[:,None],log if j==0 else (lambda *args:None))[:,0]for j,x in enumerate(E.unbind(1))],1)
        replay=np.load(SRC53/'natural/local/field.npz')['alone'][indices]
        print('wide discrepancy vs old, narrow vs old, vs one another',np.sum(wide[:,0]!=replay),np.sum(scores[:,0]!=replay),np.sum(wide!=scores),flush=True)
        data=dict(keep=np.array(keep),score=scores,wide=wide,gram=np.stack(gram))
        np.savez(d/'field.npz',**data)
        require(np.array_equal(scores[:,0],replay),'natural replay')
        bins={}
        for row,x in zip(sample,scores[:,1]):
            z=row['pos'];key=(z[4],z[6])
            require(np.array_equal(bins.setdefault(key,x),x),'leak at fixed length')
        require(all(np.isfinite(x).all()for x in data.values())and sum(v.nbytes for v in data.values())<72*2**20,'size')
        log('saving',41,41)
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,case="All 268 evaluation species with a same-genus rival from P4553. Fixed six isolated prompts each. No list or answer in prompt. Reproduce original F; in never, same lengths and template give identical output, or stop. No training on answers.",
      windows=WINDOWS,levels=POINTS,method="Keep direct attention from suffix positions to all name pieces only within the given blocks [lo,hi), outside uses complement of mid. All heads, all other edges intact. vOff keeps immediate QK, only zeros the name V contribution into suffix each block. No identity tags. Save Gram for newline, color, pre-answer, both raw and F minus no-read, within genus.",
      tests="Within-genus pairs both changed, common name has no trigram match with either scientific name and epithets are disjoint per owner; emphasize same-color pairs and >=4 candidates in genus. A-vs-B differences at color token hs20 after subtracting never, common vs scientific over both templates, compare to input mean, matched-length and same-color; no assertion unless both name types lower>.5 and above input in strict and same-color, replicated in hs12 or 28. Retain other diagnostic levels/positions. Also report one-to-many retrieval, relative rank, actual output separately. Compare early vs late and mid vs outside in color difference squared loss relative never; report windows as interventions, not additive attribution.")
    spec['recovery']='Failed suffix (natural logits nonidentical, no data released). Retain both same hidden states scored as wide 9-arm and original 1-arm. Demand exact original batch size 8, same never-side control. No tolerance changes.'
    gpu(protocol('isolated',spec,['suffix','isolated']),collect)
