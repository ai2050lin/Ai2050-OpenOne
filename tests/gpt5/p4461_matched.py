"""Same-receiver and identical four-corner comparisons for causal boundary scans."""
import p4461_resume as u
import p4461_run as c
from p4461_run import (np,Path,src,read,save,need,file_sha,digest,check_write,host,parent,os,traceback,
  f64,margin,rms,validate_plan,runtime_identity,FRAME,HERE,ARMS,LAYERS)
ROOT=c.ROOT/'matched'
D=ROOT/'local'
PF=ROOT/'preflight.json'
REF='00e0f37e772e2fb37822bfe3aef712a46c7e96eb489f82410af842f600ba3e86'
RULE=('Post hoc robustness, P4461 exposed. Test if earlier part transfer than name transfer at hs27 survives '
 'identical natural signal, same receivers and reversal of NP vs PN. Primary continuous endpoint uses '
 'four corners of each 38 two-name equal-length pair x outer/inner. For ANY transfer compare '
 'its measured double difference against negative original interaction (both P and N reverse the '
 'same double difference) for M and z9998. Norm of error divided by twice natural interaction norm. '
 'Only 1 number per name pair x order x long frame, weight all pairs equally before RMS. Require '
 'P error <=.5, N >=.5 and 95% paired bootstrap lower bound on N minus P >0 on EACH pooled order '
 'with all four long frames for both metrics at hs27; expect BOTH <=.5 at hs33. Report all endpoints, '
 'frames and orders. 5000 resamples by 38 independent pairing units seed4461. No multiple-testing claim. '
 'Additional: same receiver rows with different unique original vs two identical unique donor '
 'top token IDs among 48 candidates. Strictest also require abs natural M changes both >=.25, '
 'same direction and ratio<=1.5. Report matched and matched same number of changed tokens, both '
 'orders separately. Need >=12 clusters per order for conditional description, no inference if fewer. '
 'No refitting, never pool short. CPU 600s RAM 4GiB, 1GiB disk. No new model forwards or registration.')

def design():
    p,q,sel=u.design()
    need(file_sha(u.D/'index.json')==REF,'source')
    scripts=p['analysis']['selection']['scripts'].copy()
    scripts[Path(__file__).name]=file_sha(Path(__file__))
    p.update(title='P4461 同一物名对、内外对与相同目标首词的时序反例检查',
       hypothesis='固定完全相同的双差，hs27 部位比物名更早传递到输出，两种输入顺序均成立。',
       objective='排查不同供体、颜色、幅度和顺序造成的伪分离。',
       principle='四道题共享同一个自然交互分母。另取同接收题相同目标首词和相近分差。',
       alternatives='不同原答、问法、分差和物名样本构成。',criteria=RULE,
       analysis=dict(method_version='p4461-matched-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(scripts=scripts,parent=REF,maps=digest(sel)),required_artifact_roles=['case_results']))
    validate_plan(p)
    return p,q,sel

def double(x):
    return x[...,0,0]-x[...,0,1]-x[...,1,0]+x[...,1,1]

def contrast(base,p,n,counts):
    scale=(4*base**2).reshape(len(base),-1).sum(1)
    errors=np.stack([((v+base)**2).reshape(len(v),-1).sum(1) for v in (p,n)],axis=1)
    e=np.sqrt(errors.sum(0)/scale.sum())
    res=counts@scale
    keep=res>0
    b=np.sqrt((counts[keep]@errors)/res[keep,None])
    lo,hi=np.quantile(b[:,1]-b[:,0],[.025,.975])
    return dict(P=e[0],N=e[1],gap=e[1]-e[0],lo=lo,hi=hi,signal=rms(base),
            earlier=bool(e[0]<=.5<=e[1] and lo>0),both=bool(max(e)<=.5))

def compute(q,sel,first):
    cases=q['cases']
    pairs=np.array(sel['pairs'])
    mult=np.random.default_rng(4461).multinomial(38,[1/38]*38,5000)
    scores={}
    values={'M':{},'z':{}}
    for k in ARMS:
        with np.load(u.D/(k+'_logits.npz')) as f:
            scores[k]=f['scores']
            values['M'][k]=margin(f['raw'].astype(float),q)
        with np.load(u.D/(k+'_35.npz')) as f:values['z'][k]=f64(f['product'][:,-1])
    facts=[]
    crosses=[]
    details=[]
    frames=list(FRAME)
    full=np.stack([FRAME[f].reshape(80,2,2)[pairs].transpose(0,2,1,3) for f in frames],1)
    need(full.shape==(38,5,2,2,2) and frames[-1]=='S','shapes')
    for metric,outs in values.items():
        d={k:double(x[full]) for k,x in outs.items()}
        for j in LAYERS:
            for frame in [*frames,'long']:
                for order in ['NP','PN','all']:
                    ix=slice(0,4) if frame=='long' else slice(frames.index(frame),frames.index(frame)+1)
                    sl=slice(None) if order=='all' else int(order=='PN')
                    b,p,n=[d[k][:,ix,sl] for k in ['base','P'+str(j),'N'+str(j)]]
                    crosses.append(dict(layer=j,frame=frame,order=order,metric=metric,**contrast(b,p,n,mult)))
        for i,f,o in np.ndindex(38,5,2):
            facts.append(dict(frame=frames[f],metric=metric,order=['NP','PN'][o],pair=i,
                 first=cases[full[i,f,o,0,0]]['noun'],second=cases[full[i,f,o,1,0]]['noun'],
                 **{k:float(x[i,f,o]) for k,x in d.items()}))
    ix=full[:,:4].ravel()
    b=scores['base']
    p,n=[np.array(sel[k])[ix] for k in 'PN']
    m=values['M']['base']
    good=(b[:,13]>b[:,14])&np.isin(b[:,11],sum(q['design']['choices'],[]))
    exact=good[ix]&good[p]&good[n]&(b[ix,11]!=b[p,11])&(b[p,11]==b[n,11])
    v1=m[p]-m[ix]
    v2=m[n]-m[ix]
    small=np.minimum(abs(v1),abs(v2))
    balanced=exact&(small>=.25)&(v1*v2>0)&(np.maximum(abs(v1),abs(v2))<=1.5*small)
    def changed(j):return np.array([sum(x!=y for x,y in zip(cases[o]['ids'],cases[h]['ids'],strict=True)) for o,h in zip(ix,j)])
    same=changed(p)==changed(n)
    npfirst=np.array([cases[j]['order']=='NP' for j in ix])
    cluster=np.repeat(np.arange(38),32)
    groups=[]
    for j in LAYERS:
        def follow(code,donor):
            s=scores[code+str(j)]
            return (s[ix,11]==b[donor,11])&(s[ix,13]>s[ix,14])
        yesP,yesN=follow('P',p),follow('N',n)
        for sample,test in [('same',exact),('balanced',balanced),('equal_tokens',balanced&same)]:
            for order,cond in [('NP',npfirst),('PN',~npfirst),('all',np.ones(len(ix),bool))]:
                use=test&cond
                ng=len(np.unique(cluster[use]))
                groups.append(dict(layer=j,sample=sample,order=order,n=int(use.sum()),pairs=ng,eligible=ng>=12,
                  P=int(yesP[use].sum()),N=int(yesN[use].sum()),both=int((yesP&yesN&use).sum())))
        for k in np.flatnonzero(exact):
            details.append(dict(case_id=cases[ix[k]]['case_id'],layer=j,noun=cases[ix[k]]['noun'],order=cases[ix[k]]['order'],
                P_id=cases[p[k]]['case_id'],N_id=cases[n[k]]['case_id'],other=cases[n[k]]['noun'],donor=int(b[p[k],11]),
                P_change=float(v1[k]),N_change=float(v2[k]),balanced=bool(balanced[k]),
                same_edits=bool(same[k]),P_hit=bool(yesP[k]),N_hit=bool(yesN[k])))
    src.write_csv(D/'comparison.csv',crosses)
    src.write_csv(D/'same.csv',groups)
    src.write_csv(D/'items.csv',details)
    def passed(layer,k):
        v=[x[k] for x in crosses if x['layer']==layer and x['frame']=='long' and x['order']!='all']
        return len(v)==4 and all(v)
    host.write(D,dict(earlier=passed(27,'earlier'),both=passed(33,'both'),groups=groups),facts,crosses,first)
def main(args):
    check_write(ROOT,2**30)
    p,q,rows=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    u.verify_data()
    need(min(parent.ram())>4*2**30 and src.inventory(u.D)==read(u.D/'index.json')['files'],'resource or identity')
    if args.action=='local':
        D.mkdir()
        os.environ['AI2050_TEST_WORK_DIR']=str(D)
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            compute(q,rows,True)
            need(design()[0]==p,'drift')
            idx['state']='completed'
        except BaseException:
            idx.update(error=traceback.format_exc())
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'artifacts')
    if args.action=='verify':compute(q,rows,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
