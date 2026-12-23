"""Historical third name, same-length non-conflicting new frames. Cut name links inside two windows."""
from p4558_materials import *
PREFIX=['In a botanical field guide, describe the flowers of the plant named below.\nPlant species\n',
        'In a botanical field guide, identify the typical flower color of this plant.\nPlant species\n']
ARMS=['F','early','mid','prefix']
def texts(bank):
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    ids=lambda x:tok.encode(x,add_special_tokens=False).ids
    rows=[];post=doc()['post']
    for j,v in enumerate(bank):
        for k,name in enumerate(v['names']):
            for pre in PREFIX:
                span=v['tokens'][k];z=ids(pre+name+post);u=18+len(span)
                require(len(ids(pre))==18 and z==ids(pre)+span+ids(post)and 19<u<34 and len(z)==u+7,'span')
                rows.append(dict(ids=z,pos=[0,0,0,0,18,u-1,u,u+6]))
    return rows
def gram3(t,blocks,num,edge,n):
    buf=[]
    for i in range(num):
        y=t.cat([(r[0][i].float()*r[2][:,:,None]).sum(1)for r in blocks],0)[:6*n]
        v=t.nn.functional.normalize(y,dim=1)
        Z=(v@v.T).view(n,6,n,6).transpose(1,2)
        buf.append(Z[edge[0],edge[1]].cpu().numpy())
    return np.stack(buf)
def run(p,d):
    bank,_=old53();rows=texts(bank);n=len(bank)
    save(d/'inputs.json',dict(rows=rows,codes=[x['code']for x in bank],prefix=PREFIX,post=doc()['post']))
    groups=np.array([x['genus']for x in bank])
    frame=np.array(np.nonzero(groups[:,None]==groups[None,:]))
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=packed(t,net,old,rows);blocks=[]
        for x,k,_ in batches:
            mask=maskset(t,k,m)
            blocks.append([[x],k,positions(t,k,x.shape[1])[0],mask[1],mask[4]])
        del batches
        edge=t.tensor(frame,device='cuda')
        result=dict(edges=frame,gram0=gram3(t,blocks,1,edge,n))
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for r in blocks:
                    states,k,_,nom,other=r
                    if l==0:states.append(states[0])
                    if l==8:states.extend([states[0],states[0]])
                    masks=[m,nom if l<8 else m,nom if l<16 else m,other if l<16 else m]
                    r[0]=[old.apply(layer,pad(t,x),mask,rot)[:,:x.shape[1]].contiguous()for x,mask in zip(states,masks)]
                if l+1 in [8,12,16,20]:result['gram'+str(l+1)]=gram3(t,blocks,len(r[0]),edge,n)
                log('B'+str(l),l+1,41)
        E=t.cat([t.stack([x[ii,r[1][:,-1]]for x in r[0]],1)for r in blocks])
        score=p56.score56(t,net,E,log)[:6*n].reshape(n,3,2,4,15)
        result.update(score=score)
        log('saving',41,41);np.savez(d/'field.npz',**result)
        require(all(np.isfinite(v).all()for v in result.values()),'finite')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,history=THIRD,prefix=PREFIX,arms=ARMS,
        scope="Follow up P4558 depth on P4553 all 561 bank species, 3 names x 2 new equal-token prefixes, same suffix, implicit flower only. Exact USDA owner/alias file. Family separate relative to 346 not globally unseen. Mark altered epithets. No weight changes, no network. 3600s, peak new disk under 64 MiB.",
        design="At name queries only, disable earlier-name keys B0..7, separately B8..15, or same count immediately preceding prefix keys B8..15. Only the latter two are link count matched, not distance or dose. Save all 4 output paths and mean name Grams. F shared until treatments start; historical order from P4553, natural and blocked scored in 8-row geometry.",
        test="Primary same-genus cross-prefix common vs current and common vs historical, both epithets changed, no gold during prediction. Compare F vs early vs mid vs prefix at hs16 and direct scores across prompts. Require sign advantage CI >0 for each compared effect. Within same hue, disjoint spelling and new families elsewhere. Calculate all-six first-color accuracy, pairs all twelve, no behavior-positive claims on errors. Recheck previous perfect responses in new prompts.")
    gpu(protocol('third',spec,['third','materials'],['materials']),run)
