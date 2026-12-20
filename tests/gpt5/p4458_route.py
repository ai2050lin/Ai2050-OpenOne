"""Controlled direct effects of a native same-item part swap via B34 unit 9998."""
import traceback
import p4458_exchange as x
import p4458_run as raw
from p4458_exchange import (np,Path,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
    f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,TRAIN,INDICES)
from p4458_exchange_score import strength

ROOT=raw.ROOT/'route'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
HERE=Path(__file__).parent.resolve()
TARGET=9998
OLD_DIR=x.D
OLD={'00':'base','11':'all'}
ARMS=['00','11','10','01']
REF='49ad97fb51b70b9a6a5f585a7a19e30af1ccaaafd9912512e7fb7762b66d7100'
RULE=('All exposed. Given a whole last-position B33 product exchange within food, frame and order, '
 'does the B34 final 9998 product carry most of the actual change in part-colour competition? '
 'No use of the previous dose-mismatched controls. Two-bit intervention: first bit for context after B33 '
 'including all paths other than z9998, second bit for the intact native BF16 product of unit 9998. '
 'Require both old endpoints reproduced bit exactly. Reuse 1600 prompts, B33 prefixes, scores and previously '
 'defined 252 distinct pairs. D=sum of own versus other original answer logit margins at the two positions. '
 'Per long frame require both orders >=10 eligible, total RMS(D11-D00)>=.25, '
 'RMS(D10-D00) and RMS(D01-D11) each <=.50 total. All four frames required. '
 'Report residual ratios and signed projection share of 9998 (average of two orders of substitution), '
 'interaction RMS and direct donor hits. Exploratory split by white involvement, all-row white margins M, '
 'plus short frame, no subgroup inference. 2000 bootstrap resamples of names within frame seed 4458. '
 'Test conditional mediation, not independent colour knowledge or editing. Qwen3-14B CUDA BF16 SDPA, '
 'batch 8 left pad 64 seed 4440, no KV, disk 4GiB, free 12GiB CUDA and 9GiB RAM, 1800s. Local, no uploads.')

def design():
    p,q=x.design()
    need(file_sha(OLD_DIR/'index.json')==REF and q==read(OLD_DIR/'questions.json'),'previous endpoints')
    scripts=p['analysis']['selection']['scripts'].copy()
    for f in [Path(__file__).resolve(),HERE/'p4458_route_cuda.py']:scripts[f.name]=file_sha(f)
    p.update(title='P4458 同物内外互换经 B34 第 9998 号单元传递的颜色效应',
        hypothesis='恢复和单独移入完整乘积均足以消除至少一半内外原颜色分差变化的均方根误差。',
        principle='B33 全单元内外互换与 9998 完整乘积来自原态或交换态的二乘二交叉。',
        alternatives='共享白色调节、并行路径和条件交互。',criteria=RULE,
        objective='同名内外颜色竞争中，区分 9998 与其余通路。',
        analysis=dict(method_version='p4458-native-route-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
            selection=dict(parent=REF,scripts=scripts,arms=ARMS,parents=raw.identity()),
            required_artifact_roles=['case_results','native_field']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        capture=dict(layers=list(range(33,41)),readouts=['answer'],batch=8,pad=64,arms=ARMS,
          targets=['B34/U9998'],boundary='B33 all product swap, B34 full product 9998 restored or transferred, last only.'))
    validate_plan(p)
    return p,q

def load_data(panel,k):
    name,srcdir,n=panel
    path=srcdir/'base.npz' if k=='00' else OLD_DIR/(name+'_all.npz') if k=='11' else D/(name+'_'+k+'.npz')
    with np.load(path) as z:return {j:z[j] for j in ['scores','states','raw','up','gate','product']}

def estimate(v,ids,rng):
    a,b,c,d=[v[k] for k in ARMS]
    full=b-a
    error=c-a
    left=d-b
    z=((d-a)+(b-c))*.5
    g=full@full
    need(g>0,'zero change')
    vec=np.stack([full**2,error**2,left**2,z*full],axis=1)
    _,mapid=np.unique(ids,return_inverse=True)
    grouped=np.zeros((max(mapid)+1,4))
    np.add.at(grouped,mapid,vec)
    n=len(grouped)
    rawsum=rng.multinomial(n,[1/n]*n,2000)@grouped
    rawsum=rawsum[rawsum[:,0]>0]
    vals=rawsum[:,1:]/rawsum[:,:1]
    vals[:,:2]=np.sqrt(vals[:,:2])
    return dict(n=len(a),names=n,total=rms(full),rescue=rms(error)/rms(full),only=rms(left)/rms(full),
                z=float(z@full/g),interaction=rms(b-c-d+a),ci=np.quantile(vals,[.025,.975],axis=0).T.tolist())

def score(q):
    need(q==read(D/'questions.json'),'identity')
    rng=np.random.default_rng(4458)
    choices=q['design']['choices']
    ids=sum(choices,[])
    colors=q['design']['colors']
    hue,mat,M={},{},{}
    records=[{k:r[k] for k in ('case_id','noun','order','role','form')} for r in q['cases']]
    for k in ARMS:
        parts=[load_data(p,k) for p in PANELS]
        for p,v in zip(PANELS,parts):
            need(v['states'].shape==(6,p[2],5120),'states')
            source=load_data(p,'11' if k[1]=='1' else '00')
            for key in ('up','gate','product'):need(np.array_equal(v[key],source[key]),'mediator')
            need(np.array_equal(cap.to_bits(cap.as_float(v['up'])*cap.as_float(v['gate'])),v['product']),'product')
        rawv=np.concatenate([v['raw'] for v in parts]).astype(float)
        scores=np.concatenate([v['scores'] for v in parts])
        need(np.isfinite(scores).all() and np.isfinite(rawv).all(),'finite')
        hue[k]=color(scores,q)
        mm=[]
        for j,g in enumerate(choices):
            part=rawv[:,[ids.index(h) for h in g]]
            need(max(abs(np.logaddexp.reduce(part,1)-scores[:,j]))<1e-5,'scores')
            mm.append(part.max(1))
        mat[k]=np.stack(mm,1)
        M[k]=margin(rawv,q)
        for i,t in enumerate(records):
            t['M'+k]=float(M[k][i])
            t['answer'+k]=colors[hue[k][i]] if hue[k][i]>=0 else 'tie' if scores[i,13]==scores[i,14] else 'noncolour'
    expected=read(OLD_DIR/'conclusion.json')['frames']
    summary={}
    pairs=[]
    for label,ix in dict(old0=TRAIN[0],old1=TRAIN[1],**INDICES).items():
        first,second=hue['00'][ix[::2]],hue['00'][ix[1::2]]
        good=(first>=0)&(second>=0)&(first!=second)
        white=(first==colors.index('white'))|(second==colors.index('white'))
        names=np.array([records[i]['noun'] for i in ix])
        valid=expected[label]
        need([int(good[j::2].sum()) for j in (0,1)]==valid['eligible'],'sample')
        ds={k:strength(mat[k][ix],first,second) for k in ARMS}
        a,b=ds['00'][good],ds['11'][good]
        need(np.all(a>0) and abs(a@(a-b)/(a@a)-valid['arms']['all']['s'])<1e-10,'endpoints')
        e=dict(M=estimate({k:M[k][ix] for k in ARMS},names,rng))
        for key,mask in [('D',good),('white',good&white),('nonwhite',good&~white)]:
            e[key]=estimate({k:ds[k][mask] for k in ARMS},names[::2][mask],rng)
        sub=e['D']
        e['passed']=bool(min(valid['eligible'])>=10 and sub['total']>=.25 and max(sub['rescue'],sub['only'])<=.5)
        for j in np.flatnonzero(good):
            row=dict(group=label,noun=names[2*j],order=records[ix[2*j]]['order'],first=records[ix[2*j]]['case_id'],
                second=records[ix[2*j+1]]['case_id'],white=bool(white[j]))
            for k in ARMS:
                row['D'+k]=float(ds[k][j])
                row['hits'+k]=int(hue[k][ix[2*j]]==second[j])+int(hue[k][ix[2*j+1]]==first[j])
            pairs.append(row)
        summary[label]=e
    need(len(pairs)==252,'pairs')
    return dict(frames=summary,passed=all(summary[f]['passed'] for f in ['old0','old1','A','B'])),records,pairs

def main(args):
    import p4458_route_cuda as engine
    check_write(ROOT,4*2**30)
    p,q=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    raw.verify_data()
    need(src.inventory(OLD_DIR)==read(OLD_DIR/'index.json')['files'],'inputs')
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'questions.json',q)
                engine.run(q)
                host.write(D,*score(q),first=True)
                need(design()[0]==p,'drift')
                idx['state']='completed'
            except BaseException:
                idx['error']=traceback.format_exc()
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(D))
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'artifacts')
    if args.action=='verify':host.write(D,*score(q),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
