"""Diagnostic aliases, generic-only controls and a minimum change with Dogwood added. No edits."""
from p4516_base import *
def heads16(a):
    return [[x['genus'],x['common'].split()[-1]] for x in a]
def alts16():
    return [dict(x,j=int(x['j']))for x in readcsv16(A16) if x['status']=='ok']
def templates16(i,s,r):
    return [s[4*i],s[4*i+2],*r[0:6:2]]
def make16(q):
    a,old,ix,s,r=bundle16()
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    frames=templates16(ix[0],s,r)
    def render(name,form):
        v=frames[form];text=v['text'].replace(v['taxon'],name)
        enc=tok.encode(text,add_special_tokens=False);sp={}
        for k,word in [('N',name),('P','flower')]:
            marker=(('Plant' if form==0 else 'Plant name') if k=='N' else ('Part' if form==0 else 'Plant part'))+':\n'
            off=text.index(marker)+len(marker)
            ii=[h for h,(lo,hi)in enumerate(enc.offsets) if hi>off and lo<off+len(word)]
            need(tok.decode([enc.ids[h]for h in ii])==word,'name span')
            sp[k]=ii
        n,p=sp['N'][-1],sp['P'][-1];pos=[n,p,max(n,p)+1,len(enc.ids)-1]
        need((n<p)==(form<=2) and pos[-1]<64 and len(sp['P'])==1 and tok.decode(enc.ids)==text,'order')
        need(not set(inv.HUES).intersection(re.findall('[a-z]+',text.lower())),'no color')
        return dict(text=text,noun=name,form=form,ids=enc.ids,spans=sp,pos=pos)
    expected={(x['text']):x for x in s+r}
    req=defaultdict(list)
    def request(t,k,j,forms):
        for f in forms:req[t,f].append([k,j])
    for j,(tax,suffix)in enumerate(heads16(a)):
        request(tax,'genus',j,[1,4]);request(suffix,'last',j,[1,4])
    for h,x in enumerate(alts16()):
        request(x['name'],'alias',h,range(5))
        if x['kind']=='syn':request(x['name'].split()[0],'newgenus',h,[1,4])
    for name in ['Cornelian Cherry','Cornelian cherry dogwood','Cornelian Cherry Dogwood','European Cornel','Dogwood','dogwood','cherry','Cherry','Cornel','Cornus','flax','Linum']:
        request(name,'diagnostic',-1,range(5))
    rows=[];reuse=[]
    for (name,f),uses in sorted(req.items()):
        v=render(name,f);v['uses']=uses
        if v['text'] in expected:
            need(v['ids']==expected[v['text']]['ids'],'reuse')
            reuse.append(v)
        else:rows.append(v)
    need(len({tuple(v['ids'])for v in rows})==len(rows),'duplicates')
    pilot=[];used={u['family'] for u in a}
    for x in ref15():
        if x['family'] in used or x['screen'] or x['clash']:continue
        ns=[x['taxon'],x['genus']]
        if any((name,f) in req or render(name,f)['text'] in expected for name in ns for f in range(5)):continue
        pilot.extend(dict(render(name,f),family=x['family'],group=k)for k,name in enumerate(ns) for f in range(5))
        used.add(x['family'])
        if len(pilot)==240:break
    need(len(pilot)==240 and len({v['family'] for v in pilot})==24,'pilot')
    anchors=[]
    for j in np.linspace(0,len(a)-1,16,dtype=int):
        u=old[j*2][0]
        h=render(u['taxon'],1);need(h['ids']==u['ids'] and h['pos']==u['pos'],'anchor template')
        anchors.append(dict(h,anchor=int(4*ix[j]+2)))
    return pilot,rows,reuse,anchors
def contract16(q,p,r,u,b0):
    spec=dict(goal='P4515 common-tail ambiguity and cross-name signals. Use actual recorded aliases, generic-only input baselines and suffix controls. 616 fixed mixed-genus cases including positive Cornus, bias Linum. Generic prompts are ablations, not assigned plant facts. No novelty claim outside the fixed parent. No weight changes.',
       tests='All archived aliases, original five layouts. Primary for Cornus mas require Cornelian Cherry Dogwood, Cornelian cherry dogwood and non-overlap European Cornel all five unique full-vocab tops yellow. Separate capitalization, isolated word, near-identical suffix; prior strict support remains necessary. Test Linum and the 3 template-sensitive genera. Evaluate all aliases incl failures. Macro by subject then genus. Existing ten-hit status AND all aliases. Diagnostic only unless >=20 different-color genera across 10 families both strict with stable alias answers.',
       basic='On all species NP answer and PN color, compare genus or last whitespace word alone vs full, within genus; single-word common names are no-change controls. Preserve group logits and full-vocabulary ties as misses. Family-block 4000 resamples. Require each register accuracy gain >.05 lower>0 including strict species. No interpreting truncated names as botanical targets.',
       forecast='For binomial synonyms changing genus (primary identical epithet), forecast the new 11-color score change from generic-name-only change. Within color centered, zero vs unit vs one nonnegative slope fitted on all other families (genus equal). Evaluate same layout and opposite order+ending, no full target as input. Need R>.10 lower>0 both directions, >=20 genera/10 families. Also predict residual on new generic from original species-minus-genus residual vs zero, comparing wrong species in same genus, fixed hs33..39 vs final vs early20..27. Two forms no tuning. Need gain over mismatch and early >.05 lower>0. Otherwise do not claim specific binding.',
       layer='Fixed hs0..40 and four columns, frozen native color lens and within-genus pair margin. Prior hs33..39 and early hs20..27. Descriptive profile only. Require final lens within .15 and >=.995 agreement. No parameter attribution.',
       pilot='24 separate families in 5 layouts x 2 identities. Both pilot and actual, >=.65 pooled full-vocab unique hue top and >=.55 each layout in alias and generic pools. Controls count individually, no extra trials to ensure significance. 16 anchor scores and raw exact at every layer, PN pre-name flower and common prefixes must match.',
       resources='Qwen3-14B local, serial CUDA right-padded 64, all 41 states at name/flower/next/last, BF16. 2700s maximum, <=9GiB disk including parent hash verification. GPU >=12 GiB free, host >=9GiB. Failure stops use. No retraining.')
    plan=plan16(q,__file__,spec,[A16],['p4508_local.py','p4440_order.py','p4474_rescue.py'])
    plan.update(n=len(r),reuse=len(u),pilot=digest(p),rows=digest(r),old=digest(u),anchors=digest(b0))
    return plan
def gate16(rows,s,pilot=False):
    ok=winner15(s,read(G16/'offline_plan.json'))>=0;vals={}
    for k in [0,1]:
        for j in range(5):
            ii=[i for i,v in enumerate(rows)if v['form']==j and (v['group']==k if pilot else any(t[0] in (['alias'] if k==0 else ['genus','last','newgenus']) for t in v['uses']))]
            if len(ii):vals[str(k)+'_'+str(j)]=float(ok[ii].mean())
    need(min(vals.values())>=.55 and ok.mean()>=.65,'format '+str(vals))
    return vals
def precheck16(sub):
    first={};same=[]
    for i,x in enumerate(sub):
        for k in range(4):same.append(first.setdefault(tuple(x['ids'][:x['pos'][k]+1]),4*i+k))
    return np.array(same)
def capture16(q,p,r,b0):
    t,old,log=gpu_entry(D16);ix=[u['anchor']for u in b0]
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices'];ii=t.arange(8,device='cuda')
        for test,sub in [(True,p),(False,r+b0)]:
            tag='pilot' if test else 'main';n=len(sub);cp=precheck16(sub);sub=sub+sub[:(-n)%8];states=[];poses=[]
            for j in range(0,len(sub),8):
                pad=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids']))) for v in sub[j:j+8]]
                x,m,rot,k=old.inputs(net,pad);states.append(x);poses.append(k)
            need(t.equal(m,t.ones(64,64,dtype=t.bool,device='cuda').tril().expand_as(m)),'mask')
            for l in range(41):
                check_write(D16,(41-l)*(len(r)+16)*4*5120*2+512*2**20)
                if not test or l==40:y=t.cat([x[ii[:,None],pos] for x,pos in zip(states,poses)])[:n]
                if not test:
                    z=old.bits(y);flat=z.reshape(-1,5120)
                    need(np.array_equal(flat,flat[cp]),'prefix hs'+str(l))
                    need(np.array_equal(z[-16:],load15(read(DG/'questions.json'),l)[ix]),'anchor hs'+str(l))
                    np.save(D16/f'hs{l}.npy',z)
                if l<40:
                    with net.block(l) as layer:
                        for j,x in enumerate(states):states[j]=old.apply(layer,x,m,rot)
                if l%4==0:log(tag+str(l),l+1+(0 if test else 42),84)
            s=tr.live.base.util.logits(t,net,y[:,-1:])[:,0]
            np.save(D16/('pilot.npy' if test else 'scores.npy'),s)
            print(tag,gate16(sub[:n] if test else r,s[:n if test else len(r)],test),flush=True)
            if not test:need(np.array_equal(s[-16:,:15],load15(read(DG/'questions.json'))[ix,:15]),'score anchors')
            log(tag+'Done',42 if test else 84,84);del states,y
def main16():
    q=prior16();p,r,u,b0=make16(q);plan=contract16(q,p,r,u,b0)
    print(parent.now(),'field',len(p),len(r),len(u),len(b0),digest(plan),flush=True)
    check_write(G16,9*2**30)
    act=sys.argv[1];need(act in ['plan','local','verify'],'action')
    if act=='plan':return
    if act=='local':
        for d in [RD,DG]:files15(d,[f'hs{l}.npy'for l in range(41)])
        with GpuLease():
            d,ix=begin16(G16,plan,True)
            try:
                for key,rows in [('pilot',p),('questions',r),('reuse',u),('anchors',b0)]:save(d/(key+'.json'),rows)
                os.environ['AI2050_TEST_WORK_DIR']=str(d)
                capture16(q,p,r,b0);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(G16/'offline_plan.json')==plan,'contract')
    for k,x in [('pilot',p),('questions',r),('reuse',u),('anchors',b0)]:need(read(D16/(k+'.json'))==x,'inputs')
    hs=check16(G16);cp=precheck16(r+b0);ids=[v['anchor'] for v in b0]
    need(np.array_equal(np.load(D16/'scores.npy')[-16:,:15],load15(read(DG/'questions.json'))[ids,:15]),'anchors')
    for l in range(41):
        z=np.load(D16/f'hs{l}.npy',mmap_mode='r');f=z.reshape(-1,5120)
        need(np.array_equal(f,f[cp]) and np.array_equal(z[-16:],load15(read(DG/'questions.json'),l)[ids]),'recheck')
    print(parent.now(),hs,gate16(p,np.load(D16/'pilot.npy'),True),gate16(r,np.load(D16/'scores.npy')[:-16]))
if __name__=='__main__':main16()
