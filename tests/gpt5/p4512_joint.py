"""P4512 second CUDA run. Test a minimal joint cause across two consecutive reads."""
from p4512_heads import *
from p4512_field import execute,anchors
JR=BASE12/'joint';JD=JR/'local'
SUB=['B25','V','PV','PKV','PV36','out1','out2','out5','raw5','shift5']
AVG=['card','profile','card5','profile5','turnC','turnP','turnC5','turnP5']
CONDITIONS=ARMS12[:4]+[tag+c for tag in SUB for c in ['','_rest']]+AVG
def from12(root):
    d=root/'local';ix=read(d/'index.json')
    need(ix['files']==src.inventory(d) and ix['plan']==file_sha(root/'offline_plan.json') and
        file_sha(HERE/('p4512_'+root.name+'.py'))==read(root/'offline_plan.json')['code'],'stage '+str(root))
    return file_sha(d/'index.json')
def jplan(q):
    need(valid12()['plan']==digest(plan12(q)),'field')
    return dict(phase=4512,scope=SCOPE12,receipt=None,grid=digest(q),snapshot=q['snapshot'],field=file_sha(D12/'index.json'),
       heads=from12(HT12),effects=from12(EF12),script=file_sha(Path(__file__)),arms=CONDITIONS,
       goal='Post-hoc. Distinguish physical concentration of the prefix signal from small native routes sufficient to transfer the conditional response; test shared vs congener-specific activation changes. Same exposed data and fixed natural donors as field.',
       protocol='At hs25 set terminal to natural opposite part. At B25 AND B26 replace indicated subset from other part of same name/species only among nonterminal K,V, keeping all other prefix reads original. Recompute terminal Q and self KV each step. Each subset paired with all remaining KV. B25=only B25 swapped. P=part word. PV36=P V in G3 and G6 in both. out1/2/5 = all KV on indicated heads ranked by signed projection on pre-rounding O change, other-family card only; raw5 by head norm; shift5 same out5 shifted by +5 mod 40. Masks after GQA expansion. Mean interventions instead add delta H before O from other families (card or profile as named), separately per layer & switch order, no dependence on name or species, all heads or out5. Cyclic shift within each head by 1 coordinate, rescaled to match O dose. Same code, readouts, anchors and budget as field.',
       gate='Ten scores, each of 16 panels separately, fixed absolute donors; R>.50, signed lower>.50, paired gain>=.10 lower>0 vs complementary paths for each subset on E27-E25 (primary) and vs shift for out5. Report vs raw5 separately. Whole part vs E27-E25 kept distinct. Mean vs rolled same gate and post-round O dose match 5% RMS. Test paired benefit of matched vs crossed frame, minimum .10 lower>0. 4000 family draws. No new blind test.')
def get_selections(q):
    ranks=read(HT12/'local'/'conclusion.json')
    banks={};f=fam(q)
    for l in [25,26]:
        rank=ranks[str(l)]['selected']
        def heads(k):
            if k=='shift5':return np.roll(heads('out5'),5,axis=1)
            m=np.zeros((85,40),bool)
            for g,index in enumerate(rank[k]):m[g,index]=True
            return m
        data=np.load(D12/f'b{l}.npz')
        h=f64(data['H'][:,:2]);h=(h[:,1]-h[:,0]).reshape(2,85,2,4,5120).mean(3)
        a=np.stack([h[:,f!=t].mean(1) for t in f],0).transpose(0,2,1,3)
        five=heads('out5')[:,None,None].repeat(128,-1)
        z=np.concatenate([a,a*five],2)
        turn=np.roll(z.reshape(-1,128),1,axis=1).reshape(z.shape)
        both=np.concatenate([z,turn],2).astype('f')
        y=both.reshape(-1,5120)@f64(data['Wo']).astype('f').T
        size=np.linalg.norm(y.reshape(both.shape),axis=-1,keepdims=True)
        both[:,:,4:]*=size[:,:,:4]/size[:,:,4:]
        banks[l]=({k:heads(k) for k in ['out1','out2','out5','raw5','shift5']},both)
    return banks
def masks12(l,g,p,heads):
    # Arm, K/V, query head, position. Self is never switched here.
    mask=np.zeros((32,2,40,64),bool)
    mask[l-23,:,:,p:63]=True
    for i,k in enumerate(SUB):
        a=4+2*i
        if k=='B25':mask[a,:,:,p:63]=l==25
        elif k=='V':mask[a,1,:,p:63]=True
        elif k=='PKV':mask[a,:,:,p]=True
        elif k=='PV':mask[a,1,:,p]=True
        elif k=='PV36':mask[a,1,:,p]=np.isin(np.arange(40)//5,[3,6])
        else:mask[a,:,:,p:63]=heads[k][g][None,:,None]
        mask[a+1,:,:,p:63]=~mask[a,:,:,p:63]
    return mask
def joint(q):
    banks=get_selections(q)
    def callback(t,old,net,layer,l,Y,raw,K,V,mask,rot,p,peer,ref,bank):
        g=len(bank)%85;heads,deltas=banks[l];full=l-23
        if l==25:Y[:,1:]=raw[peer,-1:]
        else:need(t.equal(Y[:,2],raw[peer,-1]),'previous')
        Y[:,full]=raw[peer,-1]
        switches=t.as_tensor(masks12(l,g,p,heads),device='cuda')
        k=K[peer];v=V[peer]
        def patch(cut,a,w):
            a.copy_(t.where(switches[cut,0,None,:,:,None],k[None],a))
            w.copy_(t.where(switches[cut,1,None,:,:,None],v[None],w))
        att=layer.self_attn
        h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,Y,rot),K,V,change=patch)
        before=h[:,24:].clone()
        h[:,24:]=(before.float()+t.as_tensor(deltas[g],device='cuda').repeat_interleave(4,0)).to(h.dtype)
        o=att.o_proj(tr.pack(t,h))
        dose=(o[:,24:32].float()-att.o_proj(tr.pack(t,t.cat([h[:,:24],before],1)))[:,24:32].float()).norm(dim=-1)
        val=mlp(t,layer,tr.pack(t,Y)+o,l,[])[:,:32].contiguous()
        need(t.equal(val[:,0],ref[:,-1]) and t.equal(val[:,full],ref[peer,-1]) and t.equal(val[:,4],val[:,2]),'joint replay')
        bank.append(dict(dose=dose.cpu().numpy(),heads=np.stack([heads[k][g] for k in heads])[None]))
        return val
    return callback
def checkjoint(q):
    ix=read(JD/'index.json')
    need(ix['state']=='completed' and ix['plan']==digest(jplan(q))==file_sha(JR/'offline_plan.json') and ix['files']==src.inventory(JD),'joint')
    for f in ['scores','units']:
        a=np.load(JD/(f+'.npz'));u=np.load(D12/(f+'.npz'))
        for k in ['native','tail32']:
            c=a[k][:,[0,1,2,3,4],:,:15];ref=u[k][:,[0,1,2,3,2],:,:15]
            need(abs(c-ref).max()<(1e-12 if k=='native' else 1.e-4),'joint vs field')
    return ix
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['local','check']);action=arg.parse_args().action
    q=check12();plan=jplan(q)
    if action=='local':execute(JR,JD,q,plan,joint(q))
    checkjoint(q)
