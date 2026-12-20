"""P4515 post-selection factorial stress test, all eligible genera. One new prefix."""
from p4515_influence import *
from p4515_screen import FORMS,SUFFIX,Tokenizer
ORDER15=R15/'order';OD=ORDER15/'local'
SLOT='\nThe color is "'
def makeorder(q):
    t=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'));h=read(RD/'questions.json')
    old={tuple(r['ids']):j for j,r in enumerate(h)}
    items,qs,raw,full,y=panels15(q)
    main=sorted(i for k,ix in genus15(items,y,sets15(items)['clean'])for i in ix)
    fam={items[i]['family'] for i in main};codes={v['code']for v in items}
    pilot=[];seen={r['family'] for tag in ['order_failed','order_quote_failed'] for r in read(R15/tag/'local/pilot.json')}
    for v in ref15():
        if v['family'] in fam or v['code'] in codes or v['clash'] or v['family'] in seen:continue
        pilot.append(v);seen.add(v['family'])
        if len(pilot)==24:break
    need(len(pilot)==24 and len(main)==616,'sizes')
    def expand(vs,ids):
        cases=[]
        for j,v in zip(ids,vs):
            for order,end in [('NP',SLOT),('PN',SUFFIX),('PN',SLOT)]:
                for key in ['taxon','common']:
                    noun=v[key].strip()
                    pre='Which color is typical for the indicated part of this plant? Reply with one English color word.\n'
                    offsets={};text=pre
                    for tag in order:
                        text+='Plant '+('name' if tag=='N' else 'part')+':\n'
                        word=noun if tag=='N' else 'flower';offsets[tag]=(len(text),word)
                        text+=word+'\n'
                    text=text[:-1]+end
                    enc=t.encode(text,add_special_tokens=False)
                    spans={}
                    for tag,(off,word) in offsets.items():
                        k=[z for z,(a,b0) in enumerate(enc.offsets) if a<off+len(word) and b0>off]
                        need(t.decode([enc.ids[z] for z in k]).strip()==word,'span')
                        spans[tag]=k
                    a,b0=spans['N'][-1],spans['P'][-1];pos=[a,b0,max(a,b0)+1,len(enc.ids)-1]
                    need(pos[2]<pos[3]<64 and len(spans['P'])==1 and (a<b0)==(order=='NP') and t.decode(enc.ids)==text,'positions')
                    need(not set(inv.HUES).intersection(re.findall('[a-z]+',text.lower())),'color cue')
                    past=old.get(tuple(enc.ids),-1)
                    if past>=0:need(h[past]['pos']==pos and h[past]['taxon']==v['taxon'] and order=='PN' and end==SUFFIX,'legacy')
                    cases.append(dict(taxon=v['taxon'],family=v['family'],genus=v['genus'],i=int(j),name=key,order=order,ids=enc.ids,spans=spans,
                        text=text,pos=pos,gold=v['gold'],code=v['code'],old=past))
        return cases
    a=expand(pilot,[-1]*24);r=expand([items[i] for i in main],main)
    need(len({tuple(v['ids']) for v in a+r})==len(a+r),'duplicates')
    for j,v in enumerate(r[::6]):
        for k in [0,1]:
            w=r[j*6+k];source=qs[v['i']*4+2+k]
            need(w['ids'][:w['pos'][2]+1]==source['ids'][:source['pos'][2]+1],'NP prefix')
            s,t0=r[j*6+2+k],r[j*6+4+k];need(s['ids'][:s['pos'][2]+1]==t0['ids'][:t0['pos'][2]+1],'PN prefix')
    return a,r
def config15(q,a,r):
    spec=dict(question='Does the large same-name score transfer in two near-identical answer formats survive order or answer-prefix changes? Verify four post-selected candidate genera under both changes, with all 109 as denominator. Post hoc relative to first screen. Not a fresh botanical set.',
        design='Reuse P4478 NP The answer is " from right-aligned P4515. Add NP Color:, PN The answer is ", PN Color:. Same head instruction and identities. All 616 species belonging to clean mixed genera, two names each. P4514 PN exact right matches reused. Pilot 24 separate families. PN pre-name flower state and name/part pre-answer prefix must be identical under both endings. Full-vocabulary unique color coverage >=.65 aggregate and >=.55 per form by name on pilot and final. Invalid correctness counts as miss. Save 41 layers at N end, P end, next column and last non-padding column. Keep 16 duplicate anchors if enough available inside right.',
        evaluation='Original four must all be correct plus new six per species. Recount each genus with at least two stable colors. Compare within-genus deviations of 11 centered color scores across NP vs PN, same vs different prefix and names. Prespecified gain calibration: use nonnegative single coefficient on other families on matched 109 genera. No selective retuning. Treat baseline sufficient only if >=20 mixed genera across >=10 families, both species strict. Do not edit.',
        budget='CUDA serial <=2700s. Estimate <7 GiB. 9 GiB host RAM and 12 GiB free CUDA initially. Right padded 64. No weights modified.',new=SLOT)
    p=plan15(q,__file__,spec,[A15,G15,F15,RES,INF])
    p['spec']['design']=p['spec']['design'].replace('Color:', 'The color is "')
    p.update(failed=[file_sha(R15/tag/'local/index.json')for tag in ['order_failed','order_quote_failed']],repair='Bare and quoted Color: both failed pilot. Use the established P4513 suffix The color is with opening quote, another 24 separate pilot families. Same behavioral gate. No main answers seen. This tests token change only, not wholesale format robustness.')
    p['code'].update({k:file_sha(HERE/k)for k in ['p4515_screen.py','p4515_shuffle.py','p4508_local.py','p4440_order.py','p4474_rescue.py']})
    p.update(pilot=digest(a),rows=digest(r),n=len(r),reuse=sum(x['old']>=0 for x in r))
    return p
def orderids15(r):
    new=[j for j,v in enumerate(r) if v['old']<0];old=[j for j,v in enumerate(r) if v['old']>=0]
    anchors=old[:16]
    return new,old,anchors
def combine15(r,z,prev):
    new,old,anchors=orderids15(r);a=np.empty((len(r),*z.shape[1:]),dtype=z.dtype)
    a[new]=z[:len(new)];a[old]=prev[[r[j]['old'] for j in old]]
    return a
def retrieve15(r,l=None):
    f=f'hs{l}.npy' if l is not None else 'scores.npy'
    return combine15(r,np.load(OD/f,mmap_mode='r'),np.load(RD/f,mmap_mode='r'))
def behavior15(s,q):
    p=(winner15(s,q)>=0).reshape(-1,3,2).mean(0)
    need(p.min()>=.55 and p.mean()>=.65,'calibration '+str(p))
    return p.tolist()
def orderprefix15(a):
    z=a.reshape(-1,3,2,4,5120)
    need((z[:,1:,:,1]==z[0,1,0,1]).all() and np.array_equal(z[:,1,:,:3],z[:,2,:,:3]),'causal PN')
def runorder(q,a,r):
    t,old,log=gpu_entry(OD);new,past,anchors=orderids15(r);ix=[r[j]['old'] for j in anchors]
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices'];ii=t.arange(8,device='cuda')
        for pilot,sub in [(True,a),(False,[r[j]for j in new+anchors])]:
            tag='pilot' if pilot else 'main';n=len(sub);sub=sub+sub[:(-n)%8]
            states=[];poses=[]
            for j in range(0,len(sub),8):
                padded=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids']))) for v in sub[j:j+8]]
                x,m,rot,k=old.inputs(net,padded);states.append(x);poses.append(k)
            for l in range(41):
                check_write(OD,round((41-l)*(len(r)+16)*4*5120*2+512*2**20))
                if not pilot or l==40:
                    y=t.cat([x[ii[:,None],p]for x,p in zip(states,poses)])[:n]
                if not pilot:
                    z=old.bits(y);prev=np.load(RD/f'hs{l}.npy',mmap_mode='r')
                    if ix:need(np.array_equal(z[len(new):],prev[ix]),'old anchor')
                    orderprefix15(combine15(r,z,prev));np.save(OD/f'hs{l}.npy',z)
                if l<40:
                    with net.block(l) as layer:
                        for i,v in enumerate(states):states[i]=old.apply(layer,v,m,rot)
                if l%5==0:log(tag+str(l),l+1+(0 if pilot else 42),84)
            s=tr.live.base.util.logits(t,net,y[:,-1:])[:,0]
            np.save(OD/('pilot.npy' if pilot else 'scores.npy'),s)
            if not pilot:
                before=np.load(RD/'scores.npy')
                if ix:need(np.array_equal(s[len(new):,:15],before[ix,:15]),'output anchors')
                s=combine15(r,s,before)
            print(tag,behavior15(s,q),flush=True);log(tag+'Done',42 if pilot else 84,84)
            del states,y
def verifyorder(q,a,r):
    p=config15(q,a,r);hs=stageindex15(ORDER15)
    need(read(ORDER15/'offline_plan.json')==p and read(OD/'questions.json')==r and read(OD/'pilot.json')==a,'order')
    behavior15(np.load(OD/'pilot.npy'),q);behavior15(retrieve15(r),q)
    qs=read(DG/'questions.json');si=[v['i']*4+2+int(v['name']=='common') for j,v in enumerate(r) if j%6<2]
    for l in range(41):
        z=retrieve15(r,l);orderprefix15(z);prev=load15(qs,l)
        need(np.array_equal(z.reshape(-1,3,2,4,5120)[:,0,:,:3].reshape(-1,3,5120),prev[si,:3]),'NP prefix')
    return hs
def main():
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['plan','local','verify']);act=arg.parse_args().action
    q=prepare15();a,r=makeorder(q);p=config15(q,a,r)
    if act!='verify':ORDER15.mkdir(exist_ok=True);b.host.freeze(ORDER15/'offline_plan.json',p)
    print(parent.now(),digest(p),p['n'],p['reuse'],flush=True)
    if act=='plan':return
    if act=='local':
        check_write(ORDER15,8*2**30)
        with GpuLease():
            OD.mkdir();save(OD/'questions.json',r);save(OD/'pilot.json',a)
            os.environ.update(AI2050_TEST_WORK_DIR=str(OD))
            ix=dict(state='failed',start=parent.now(),plan=digest(p))
            try:
                runorder(q,a,r);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(files=src.inventory(OD),end=parent.now());save(OD/'index.json',ix)
    print(parent.now(),verifyorder(q,a,r))
if __name__=='__main__':main()
