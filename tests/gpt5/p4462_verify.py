"""P4462 independent CPU arithmetic and source audit on the original machine. No model calls."""
import p4462_run as e
import p4462_score as sc
import p4462_path as w
import p4462_resume as u
from p4462_run import (np,Path,src,read,need,file_sha,digest,check_write,host,a,r,
    validate_plan,FRAME,f64,NINE,cap,WHITE,margin)
ROOT=e.ROOT.parent
tab=r.verify.tab

def manifest(folder,mod):
    d=folder/'local'
    pf=read(folder/'preflight.json')
    p=read(folder/'plan.json')
    if mod is not None:need(p==mod.design()[0],'design')
    else:need(p['criteria']==e.RULE,'failure')
    need(digest(p)==pf['plan_sha256'] and
        validate_plan(p)==(pf['acquisition_key'],pf['analysis_key']),'preflight')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('completed','running') for m in pf['matches']),'duplicate')
    idx=read(d/'index.json')
    need(idx['run_id'] is None and idx['files']==src.inventory(d),'local')
    need(idx['state']==('failed' if mod in (None,w) else 'completed'),'state')
    if mod is None:need('UnboundLocalError' in idx['error'],'failure')
    if mod in (w,u):
        runtime=read(d/'runtime.json')
        need(runtime['plan']==file_sha(mod.PLAN) and runtime['receipt']==file_sha(mod.PF)
             and runtime['snapshot']==read(w.D/'questions.json')['snapshot'],'snapshot')
    return dict(folder=d.relative_to(ROOT).as_posix(),status=idx['state'],start=idx['start'],end=idx['end'],
        index=file_sha(d/'index.json'),plan=digest(p),id=pf['preflight_id'],preflight=file_sha(folder/'preflight.json'),
        candidates=len(pf['matches']),historical=len(pf['historical_matches']))

def add(x,y):
    # FP32 exact sum then convert to BF16 with nearest-even rounding.
    word=(cap.as_float(x)+cap.as_float(y)).astype(np.float32).view(np.uint32)
    return ((word+0x7fff+((word>>16)&1))>>16).astype(np.uint16)

def check_suffix(sel):
    def load(l,k):
        with np.load(w.D/f'hs{l}.npz') as f:return f[k]
    ix=np.array(sel['indices'])
    partner=np.arange(len(ix))^1
    need(np.array_equal(load(35,'all'),load(35,'base')[partner]),'donor hs35')
    with np.load(w.D/'native.npz') as f:
        post,write,z=f['post'],f['write'],f['z']
    need(np.array_equal(load(35,'mlp'),add(post,write[partner])),'donor mlp')
    need(np.array_equal(load(35,'base'),add(post,write)),'recipient')
    products=[]
    for _,folder,_ in e.PANELS:
        with np.load(folder/'natural_b34.npz') as f:products.append(f['product'][0][:,NINE])
    need(np.array_equal(z,np.concatenate(products)[ix]),'donor inputs')
    with np.load(w.D/'clamped.npz') as out:
        traces={}
        for l in range(35,40):
            with np.load(w.D/f'writes{l}.npz') as f:att,mlp=f['attention'],f['mlp']
            def step(x):return add(add(x,att),mlp)
            need(np.array_equal(step(load(l,'base')),load(l+1,'base')),'suffix identity')
            for k in w.CLAMP:traces[k+str(l)]=load(l,k)
            traces={k:step(v) for k,v in traces.items()}
        need(set(out.files)==set(traces) and all(np.array_equal(out[k],x) for k,x in traces.items()),'clamp')

def raw_check(q,sel):
    white=q['design']['choices'][WHITE]
    tokens=sum(q['design']['choices'],[])
    mask=np.isin(tokens,white)
    raw={}
    top={}
    for code in w.ARMS+[k+str(i) for k in w.CLAMP for i in range(35,40)]:
        with np.load(u.D/(code+'_logits.npz')) as f:
            a0,s=f['raw'].astype(float),f['scores']
        raw[code]=a0[:,mask].max(1)-a0[:,~mask].max(1)
        top[code]=(s[:,13]>s[:,14])&np.isin(s[:,11],white)
    cases=tab(u.D/'cases.csv')
    ix=np.array(sel['indices'])
    need(len(cases)==len(ix)==1840,'row count')
    for code in raw:
        need(np.array_equal(raw[code],np.array([float(v[code]) for v in cases])) and
             np.array_equal(top[code],[v[code+'_white']=='True' for v in cases]),'cases '+code)
    need(all(v['recipient']==q['cases'][i]['noun'] and v['donor']==q['cases'][i^1]['noun'] and
         float(v['target'])==raw['base'][i^1] for i,v in enumerate(cases)),'directions')
    table=tab(u.D/'groups.csv')
    overview=[]
    for group in ('fixed','random'):
        for frame in w.START:
            sub=np.array([n for n,v in enumerate(cases) if v['group']==group and v['frame']==frame])
            for kind in ('all','kept','equal'):
                i=sub if kind=='all' else sub[[cases[n][kind]=='True' for n in sub]]
                if not len(i):continue
                base=raw['base'][i]
                target=raw['base'][i^1]
                need(len(i)%4==0,'pair')
                for code in raw:
                    matched=[v for v in table if (v['group'],v['frame'],v['subset'],v['arm'])==(group,frame,kind,code)]
                    need(len(matched)==1,'lookup')
                    rec=matched[0]
                    err=np.linalg.norm(raw[code][i]-target)
                    null=np.linalg.norm(base-target)
                    if null:need(np.isclose(err/null,float(rec['relative'])),'ratio')
                    need(int(rec['white_loss'])==int((top['base'][i]&~top[code][i]).sum()),'loss')
                    if code in w.CLAMP:
                        first=raw[code+'35'][i]-base
                        last=raw[code][i]-base
                        overview.append(dict(group=group,frame=frame,subset=kind,arm=code,n=len(i),
                            equal=int((abs(first)==abs(last)).sum()),amplified=int((abs(first)<abs(last)).sum()),
                            reduced=int((abs(first)>abs(last)).sum()),reversed=int((first*last<0).sum()),
                            direct=e.rms(first),free=e.rms(last),reaction=e.rms(last-first)))
    src.write_csv(ROOT/'suffix.csv',overview)

def main():
    check_write(ROOT,2**30)
    print('P4462 prior and plan verification',flush=True)
    u.verify_data()
    runs=[manifest(ROOT,None),manifest(e.ROOT,e),manifest(w.ROOT,w),manifest(u.ROOT,u)]
    need(runs[0]['end']<runs[1]['start'] and runs[1]['end']<runs[2]['start'] and runs[2]['end']<runs[3]['start'],'serial')
    print('P4462 original pairing, prediction and decomposition',flush=True)
    _,q,rows=e.design()
    sc.compute(q,rows,False)
    _,q,sel=w.design()
    print('P4462 products, BF16 writes, scores and directions',flush=True)
    check_suffix(sel)
    u.evaluate(q,sel,False)
    checks=read(u.D/'readout_checks.json')
    for k in ['original','slots' if 'slots' in checks else 'full64']:
        need(all(v['mismatch']==0 for v in checks[k].values()),'exact replay')
    with np.load(u.D/'base_logits.npz') as f:
        for key in ['raw','scores']:
            need(np.array_equal(f[key],u.natural(key)[sel['indices']]),'base '+key)
    raw_check(q,sel)
    a.freeze(ROOT/'verification.json',dict(runs=runs,previous=e.PRIOR,verifier=file_sha(Path(__file__)),
        suffix=file_sha(ROOT/'suffix.csv'),scope='local CPU replay of exposed data, no registration or upload'))
    print('verified',file_sha(ROOT/'verification.json'))

if __name__=='__main__':main()
