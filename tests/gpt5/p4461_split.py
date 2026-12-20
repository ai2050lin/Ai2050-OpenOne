"""Which term of the B33 residual addition accounts for the rise in local leak predictability?"""
import p4461_natural as n
from p4461_natural import (np,Path,r,src,read,save,need,file_sha,digest,check_write,cap,host,parent,os,traceback,
  f64,margin,rms,validate_plan,runtime_identity,FRAME,NINE,HERE,t,m,g,a,c,z)
ROOT=c.ROOT/'split'
D=ROOT/'local'
PF=ROOT/'preflight.json'
REF='33cd0dd2eabd0cf3a057b3cef5991e9f45ef81bcc8552d284fab6d3332c91c48'
RULE=('Exploratory conditional decomposition of P4461 natural rise hs33 to hs34. Same 2336 cached rows. '
 'At B33 final residual h, post-attention p, MLP write w, use h, p, BF16(h+w), BF16(p+w) as states. '
 'The third is residual removal only: w retains its natural conditioning on attention. Also use p plus '
 'mean w over 192 pilot food rows to detect common gain vs item-dependent information. Recompute gamma, '
 'gate and effective projected coefficient of each frozen P4460 BF16 update on 9998. Same pass as natural: '
 '21/41 worst nouns and 33/41 magnitudes within 25%, zero false safe on fitted-out rows, no recalibration. '
 'Compare continuous local projection of BF16-rounded weights to prior BF16 local truth. Compare B34 z raw read and '
 'the paired 57 contrast, centered part contrast. Test if only omitting direct attention still passes, '
 'and if restoring w alone removes the gain. Also factor leak into input address scalar and gate, '
 'replacing one at a time from h to p+w. For each component relative RMS to the true local change '
 'require transfer and rescue errors <=.50 on untrained non-target rows, A, B and external guards separately (old forms in-fit controls), '
 'and for >=half of 41 targets. Fixed background, no model forward, no inference of parameter locality. '
 'Targets selected on old forms. Exposed controls for diagnosis. CPU 600s 6GiB RAM disk 1GiB.')

def design():
    p,q,rows=n.design()
    need(file_sha(n.D/'index.json')==REF,'natural proof')
    script=p['analysis']['selection']['scripts'].copy()
    script[Path(__file__).name]=file_sha(Path(__file__))
    p.update(title='P4461 第 33 块残差和 MLP 写入对最坏泄漏的贡献',
       hypothesis='省掉注意力直接相加项且保留条件化 MLP 写入能保留泄漏可预报性。',
       objective='区分 B33 两条增量、门值与物体选择引起的差异。',
       principle='同一原态各项相加及局部计算，扣除共同增量，和冻结测试比较。',
       alternatives='激活门控、平均增量、早期输入延续、有限精度。',criteria=RULE,
       analysis=dict(method_version='p4461-component-v1',code_sha256=digest(script),scoring_sha256=digest(RULE),
           selection=dict(scripts=script,parent=REF,rows=digest(rows)),required_artifact_roles=['case_results']))
    validate_plan(p)
    return p,q,rows

def fields():
    boxes=[]
    for folder,sl in zip(a.FOLDERS,a.SLICES):
        with np.load(folder/'natural_b33.npz') as f, np.load(folder/'states_32.npz') as s:
            data=s['states']
            b={k:f64(f[k][0,sl]) for k in ('post','write','output')}
            b['before']=f64(data[1,sl,-1])
            need(np.array_equal(b['output'],f64(data[2,sl,-1])),'hs34')
            boxes.append(b)
    return {k:np.concatenate([v[k] for v in boxes]) for k in boxes[0]}

def compute(q,rows,first):
    y,wu,wg,truth,ids,dw=n.load(q)
    b=fields()
    x,p,w,actual=[b[k] for k in ['before','post','write','output']]
    need(np.array_equal(z.rounded(p+w),actual),'B33 addition')
    cases=[]
    summary=[]
    pairs=[]
    stored={}
    gates={}
    addresses={}
    for key,state in [('before',x),('post',p),('skip',z.rounded(x+w)),('mean',z.rounded(p+w[n.TRAIN].mean(0))),('after',actual)]:
        v=n.norm(state)
        gate=r.silu(v@wg.T)[:,[-1]]
        address=v@dw.T
        gates[key]=gate
        addresses[key]=address
        score=gate*address
        guess=(v@wu.T)[:,-1]*gate[:,0]
        stored[key]=score
        stored[key+'_z']=guess
        for k,ix in FRAME.items():
            err=guess[ix]-y[ix,0]
            pairs.append(dict(arm=key,frame=k,rms=rms(err),relative=rms(err)/rms(y[ix,0]-y[n.TRAIN,0].mean()),
                    part=rms(n.centered(err))/rms(n.centered(y[ix,0])),paired=rms(n.paired(err))/rms(n.paired(y[ix,0]))))
    stored['address']=gates['before']*addresses['after']
    stored['gate']=gates['after']*addresses['before']
    stored['post_address']=gates['post']*addresses['after']
    stored['post_gate']=gates['after']*addresses['post']
    with np.load(n.D/'predictions.npz') as f:
        for j,k in [(33,'before'),(34,'after')]:
            need(np.array_equal(stored[k],f[f'{j}_final_local']) and np.array_equal(stored[k+'_z'],f[f'{j}_final_raw']),'replay')
    for k,score in stored.items():
        if k.endswith('_z'):continue
        table=[dict(arm=k,**v) for v in n.harms(truth,score,ids,rows)]
        cases.extend(table)
        flag={col:sum(int(v[col]) for v in table) for col in ('match','within','exact','false_safe')}
        summary.append(dict(arm=k,**flag,passed=bool(flag['match']>=21 and flag['within']>=33 and not flag['false_safe']),
              typical=float(np.median([v['forecast']/v['leak'] for v in table]))))
    # Old forms are fitted; report them only as controls. New A, B and excluded guards by cohort.
    stats=[]
    for panel,ix in {**FRAME,'extra':np.arange(1600,2336),'unfitted':np.arange(640,2336)}.items():
        valid=a.T[ix,None]!=ids
        for tag,base,up,other in [('address','before','address','gate'),('post_address','post','post_address','post_gate'),
            ('write','before','skip','post')]:
            diff=(stored['after'][ix]-stored[base][ix])*valid
            ua=(stored[up][ix]-stored[base][ix])*valid
            b0=(stored[other][ix]-stored[base][ix])*valid
            def ratio(v):
                return np.linalg.norm(v)/np.linalg.norm(diff),np.linalg.norm(v,axis=0)/np.linalg.norm(diff,axis=0)
            transfer,tr=ratio(diff-ua)
            restore,re=ratio(b0)
            rev,r0=ratio(diff-b0)
            back,r1=ratio(ua)
            stats.append(dict(panel=panel,term=tag,e=transfer,r=restore,count=int(((tr<=.5)&(re<=.5)).sum()),
                opposite=rev,opposite_restore=back,opposite_count=int(((r0<=.5)&(r1<=.5)).sum()),
                share=float(np.sum((ua+diff-b0)*diff)*.5/np.sum(diff*diff))))
    if first:np.savez(D/'components.npz',**stored)
    with np.load(D/'components.npz') as f:
        need(all(np.array_equal(v,f[k]) for k,v in stored.items()),'local predictions')
    src.write_csv(D/'effects.csv',stats)
    src.write_csv(D/'groups.csv',summary)
    host.write(D,dict(summary=summary),cases,pairs,first)

def main(args):
    check_write(ROOT,2**30)
    p,q,rows=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    c.verify_data()
    need(src.inventory(n.D)==read(n.D/'index.json')['files'],'natural inventory')
    need(min(parent.ram())>6*2**30 and src.inventory(z.D)==read(z.D/'index.json')['files'],'resource or identity')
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
