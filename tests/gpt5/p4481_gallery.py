"""New prescribed candidate gallery. Externally evaluate alternate spellings and vernacular names."""
import p4481_names as names
import p4481_source as src0
from p4481_source import (tan,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,LAST,BASE,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,plan_for)
ROOT=BASE/'gallery';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='405fb1e5cf44f3f79d742b656fe8a0712a01c03a90c2faa62cabae0577ff33e8'
RULE=('Prior P4478 sentence frame; P4481 new accepted and listed alternate binomial plus common names one per genus. '
 'Pilot 8, main 64, 16 absent common only. Unique color as first full-vocabulary token >=.65 per split and >=.55 '
 'per naming form; stop after pilot failure. 41 natural endpoints, head pair A/B. Reference agreement descriptive. '
 'Retrieve common name query to accepted name vs mean of accepted and listed scores. Also listed to accepted. '
 'Mean-center each view across query pool or enrolled rows, norm then cosine. Native A+B, hs32 terminal, equal '
 'blend A/B concatenation and hs32, noun last hs28, mean input embedding, character 3-grams. Primary hs32 dual '
 'gallery vs hs32 single and best lexical, require +.05 family lower>0 over each, >=.50 raw plus >=.40 accepted '
 'correct with top gap >.05 and <=1/16 missing false accepts. Report exact same-origin three name agreement and '
 'strict first reference matches, gold never used to rank. 4000 family resamples, small open group. No persistent '
 'editing or botanical claims. GPU12GiB RAM9GiB disk1GiB time1800s, stored peak 215MiB.')
def design():
    q=read(names.D/'roster.json')
    plan,_,s=plan_for(__file__,'gallery','P4481 未问属的三名称花色稳定性及缺候选拒识',
        '加入登记的分类异名，有机会改善从俗名定位学名的能力。',
        '固定各自分词和提示，在原始嵌入、注意力头、末位和字符上比较单名与双名候选。',RULE,q,
        dict(seed=4440,parent=REF,roster=file_sha(names.D/'roster.json')),['p4481_source.py','p4481_names.py'],True,range(41),
        'New roster. Native name end and answer, pre-O A/B, mean name embedding, first score only.')
    plan['dataset']['exposure']='Original P4478 template. P4481 new primary genera within audited roster, prior aliases not perfectly excluded.'
    validate_plan(plan);return plan,q,s
def prior():
    need(file_sha(names.D/'index.json')==REF,'names')
    b.prior(names);names.prior()
def gate(q,rows,sc):
    y=b.color(sc,q);good=y>=0
    rates={k:float(good[[j for j,u in enumerate(rows) if u['name']==k]].mean()) for k in ['taxon','listed','common']}
    return dict(rate=float(good.mean()),valid=int(good.sum()),by=rates,passed=bool(good.mean()>=.65 and min(rates.values())>=.55))
def run(q,s):
    t,old,log=base.n.runner(D,1800,12);t.backends.cuda.matmul.allow_tf32=False
    save(D/'questions.json',q)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        for stage,rows in [('pilot',q['cases'][:24]),('main',q['cases'][24:])]:
            z=[old.inputs(net,rows[i:i+8]) for i in range(0,len(rows),8)]
            states=[x[0] for x in z];meta=[x[1:] for x in z];del z
            noun=t.from_numpy(paths.role(rows)==2).cuda()
            em=t.cat([x.float() for x in states]);avg=(em*noun[:,:,None]).sum(1)/noun.sum(1,keepdim=True);del em
            np.save(D/(stage+'_input.npy'),avg.cpu().numpy())
            def record(l):
                y=t.cat([x[t.arange(8,device='cuda')[:,None],m[2]] for x,m in zip(states,meta)])
                np.save(D/(stage+f'_hs{l:02d}.npy'),old.bits(y))
            record(0)
            for l in range(40):
                with net.block(l) as layer:
                    if l in HEAD:
                        box=[];h=HEAD[l]
                        def hook(module,args):box.append(args[0][:,-1,128*h:128*(h+1)].clone())
                        handle=layer.self_attn.o_proj.register_forward_pre_hook(hook)
                    for j,(mask,rot,pos) in enumerate(meta):states[j]=old.apply(layer,states[j],mask,rot)
                    if l in HEAD:
                        handle.remove();np.save(D/(stage+f'_head{l}.npy'),old.bits(t.cat(box)))
                record(l+1)
                if l%5==0:log(stage+str(l),l+1+(41 if stage=='main' else 0),82)
            out=t.cat([x[:,-1] for x in states])
            scores=base.util.logits(t,net,out[:,None])[:,0];np.save(D/(stage+'_scores.npy'),scores)
            report=gate(q,rows,scores);save(D/(stage+'_gate.json'),report)
            log(stage,41 if stage=='pilot' else 82,82)
            if not report['passed']:break
def cosine(a,b0):
    return r.unit(a-a.mean(0))@r.unit(b0-b0.mean(0)).T
def feature(rows):
    grams=[{v['noun'].lower()[i:i+3] for i in range(len(v['noun'])-2)} for v in rows]
    dic={v:i for i,v in enumerate(sorted(set().union(*grams)))}
    X=np.zeros((len(rows),len(dic)))
    for i,w in enumerate(grams):X[i,[dic[v] for v in w]]=1.
    return dict(char=X,embedding=np.load(D/'main_input.npy').astype(float),
        noun=f64(np.load(D/'main_hs28.npy')[:,0]),hs32=f64(np.load(D/'main_hs32.npy')[:,1]),
        heads=np.column_stack([f64(np.load(D/f'main_head{l}.npy')) for l in HEAD]))
def measure(S):
    best=S.argmax(1);second=np.partition(S,-2,axis=1)[:,-2]
    margin=S.max(1)-second;ok=(best[:64]==np.arange(64))&(margin[:64]>0)
    return dict(n=len(S),right=int(ok.sum()),accepted=int((ok&(margin[:64]>.05)).sum()),
        bad=int((~ok&(margin[:64]>.05)).sum()),absent=int((margin[64:]>.05).sum())),ok
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(q==read(D/'questions.json'),'input')
    rep={};tab=[];stats=[]
    for stage,rows in [('pilot',q['cases'][:24]),('main',q['cases'][24:])]:
        scores=np.load(D/(stage+'_scores.npy'));out=gate(q,rows,scores)
        need(out==read(D/(stage+'_gate.json')),'gate');rep[stage]=out
        y=b.color(scores,q);g=np.array([v['gold'] for v in rows])
        tab.extend(dict(id=v['case_id'],name=v['noun'],taxon=v['taxon'],kind=v['name'],choice=int(y[i]),gold=int(g[i]),agree=bool(g[i]==y[i])) for i,v in enumerate(rows))
        if not out['passed']:return rep,tab,[]
    fam=np.array([v['family'] for v in rows[:192:3]]);truth=g[:192].reshape(64,3);pick=y[:192].reshape(64,3)
    need((truth==truth[:,:1]).all(),'groups')
    rep['colors']=dict(valid=(pick>=0).sum(0).tolist(),agreement=(pick==truth).sum(0).tolist(),
        same=int(((pick==pick[:,:1]).all(1)&(pick[:,0]>=0)).sum()),all_three=int((pick==truth).all(1).sum()))
    accepted=np.arange(0,192,3);listed=accepted+1;common=np.r_[accepted+2,192:208]
    values={};hits={}
    for key,x in feature(rows).items():
        a=cosine(x[common],x[accepted]);c=cosine(x[common],x[listed])
        values[key]=[a,(a+c)*.5,cosine(x[listed],x[accepted])]
    values['blend']=[(x+y)*.5 for x,y in zip(values['hs32'],values['heads'])]
    for k,vs in values.items():
        for arm,S in zip(['single','dual','listed'],vs):
            out,ok=measure(S)
            hits[k+arm]=ok
            stats.append(dict(method=k,arm=arm,**out))
    sav={k+str(i):v for k,vs in values.items() for i,v in enumerate(vs)}
    if first:np.savez(D/'similarity.npz',**sav)
    stored=np.load(D/'similarity.npz')
    need(all(np.allclose(v,stored[k],atol=1e-10) for k,v in sav.items()),'cosine')
    gains={k:flow.prev.ratio(hits['hs32dual'].astype(float)-hits[k],np.ones(64),fam)
           for k in ['hs32single','chardual','embeddingdual']}
    primary=next(x for x in stats if x['method']=='hs32' and x['arm']=='dual')
    rep['primary']=dict(count=primary,gains=gains,passed=bool(primary['right']>=32 and primary['accepted']>=26 and
           primary['absent']<=1 and all(v[0]>=.05 and v[1]>0 for v in gains.values())))
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
