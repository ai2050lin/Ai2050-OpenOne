"""Can a template-only gain explain the improved local projection? No new inference."""
import traceback
import p4459_compare as g
from p4459_compare import (c,m,t,a,np,src,read,need,save,file_sha,digest,check_write,host,parent,validate_plan,
    runtime_identity,f64,margin,rms,FRAME,PANELS,CPU,Path)
from p4459_predict import differential
ROOT=m.ROOT/'scale'
D=ROOT/'local'
PF=ROOT/'preflight.json'
REF='e07a66649186a276221d043138c59b34705c1eb26cca1800f9e0bce0ed2ba208'
RULE=('P4459 local follow-up after seeing corrected scale on 17s, exploratory only. 9 common units '
 'transfer only. Freeze all colours and 80 names. Predict conditional change given natural logits and '
 'B34 product changes; additive logit projection with (a) legacy fixed scale, (b) inverse median natural '
 'hs40 RMS from 24 pilot foods in that frame, (c) inverse per-row natural hs40 RMS. No treatment output '
 'features and no use of response labels except scoring. Test if c lowers delta-D RMSE relative to b by '
 '>=10 percent in EACH long wording, and keeps 57 frozen pair delta-M difference RMSE <=.75 of zero, '
 'every long wording. Report residual all-hue vector errors, worst margin error, role-and-order coverage '
 'and held-still-white subsample. Paired bootstrap of eligible names for delta-D RMSE difference '
 'seed4459 n2000. Not an unconditional predictor, no GPU, no registry, CPU cap300s disk 1GiB.')

def design():
    p,q,sel=g.design()
    need(file_sha(g.D/'index.json')==REF,'prior')
    scripts=p['analysis']['selection']['scripts'].copy()
    scripts[Path(__file__).name]=file_sha(Path(__file__))
    p.update(title='P4459 九个共同单元的尺度校准和同色差异预测',criteria=RULE,
        objective='区分按问法校准和按物体自然输出校准，检验同色差异。',
        principle='同一批实测干预并排比较固定、试跑模板和基线逐题尺度。',
        hypothesis='逐题条件预测在四种长问法均比试跑尺度改善一成，且能减少同色对象差异预测误差。',
        alternatives='题干造成共同增益、相消、稀少的异色组、末层计算及取最大值。',
        analysis=dict(method_version='p4459-scale-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(compare=REF,prior=m.PARENT,scripts=scripts,environment=digest(runtime_identity())),
          required_artifact_roles=['case_results']))
    validate_plan(p)
    return p,q,sel

def s40(path):
    with np.load(path/'base.npz') as f:return np.sqrt(np.mean(f64(f['states'][-1])**2,axis=1)+1e-6)

def rms_ci(guess,ref,truth,names,rng):
    values=np.stack([(guess-truth)**2,(ref-truth)**2],axis=1)
    ids,ix=np.unique(names,return_inverse=True)
    n=len(ids)
    a=np.zeros((n,3))
    np.add.at(a,ix,np.column_stack([values,np.ones(len(ix))]))
    z=rng.multinomial(n,[1/n]*n,2000)@a
    err=np.sqrt(z[:,:2]/z[:,2:])
    return np.quantile(err[:,0]-err[:,1],[.025,.975]).tolist()

def score(q,sel):
    idx=sel['shared']
    with np.load(CPU/'basis.npz') as f:coeff=f['coeff'][idx]
    common=read(CPU/'selection.json')['scale']
    u=np.concatenate([m.field(k,path)['product'][:,idx] for k,path,n in PANELS])@coeff
    base,y=m.base(q)
    case=np.concatenate([1/s40(path) for k,path,n in PANELS])
    scales=np.zeros(1600)
    allrows=a.rows()
    for key,ix in FRAME.items():
        pilot=1600+ix[:96] if key in ('old0','old1') else a.PILOT[key]
        need(len({allrows[j]['noun'] for j in pilot})==24 and all((allrows[i]['role'],allrows[i]['order'])==
            (allrows[j]['role'],allrows[j]['order']) for i,j in zip(ix[:96],pilot,strict=True)),'pilot')
        path=a.FOLDERS[3 if key in ('old0','old1') else 5 if key=='B' else 4]
        offset=1600 if key in ('old0','old1') else 1792
        if key=='B':local=m.TRAIN[1][:96]
        else:local=pilot-offset
        need([r['case_id'] for r in np.array(read(path/'questions.json')['cases'] if isinstance(read(path/'questions.json'),dict)
               else read(path/'questions.json'))[local]]==[allrows[i]['case_id'] for i in pilot],'pilot identity')
        scales[ix]=1/np.median(s40(path)[local])
    preds=dict(zero=base,fixed=base+u,frame=base+u*(scales/common)[:,None],case=base+u*(case/common)[:,None])
    observed=np.concatenate([g.load_data(p,'shared_in')['raw'] for p in PANELS]).astype(float)
    hues=q['design']['colors']
    ids=sum(q['design']['choices'],[])
    def vec(v):
        z=np.stack([v[:,[ids.index(i) for i in c]].mean(1) for c in q['design']['choices']],1)
        return z-z.mean(1,keepdims=True)
    def gap(v):return m.gaps(v,q,y)-m.gaps(base,q,y)
    def white(v):return margin(v,q)-margin(base,q)
    x=gap(observed)
    w=white(observed)
    V=vec(observed-base)
    gp={k:gap(v) for k,v in preds.items()}
    wp={k:white(v) for k,v in preds.items()}
    with np.load(g.D/'forecast.npz') as f:
        need(all(np.allclose(gp[k],f[ref]-m.gaps(base,q,y),rtol=0,atol=1e-8)
          for k,ref in [('case','shared_case'),('fixed','shared')]),'prior')
    valid=m.valid_pairs(y)
    ab=a.frozen.read_pairs()
    rng=np.random.default_rng(4459)
    report={}
    table=[]
    subgroups=[]
    for key,ix in FRAME.items():
        ii=ix[::2]//2
        sel2=ii[valid[ii]]
        stable=(y[ix].reshape(80,2,2).transpose(0,2,1).reshape(160,2)==hues.index('white')).all(1)[ab].all(1)
        ci=rms_ci(gp['case'][sel2],gp['frame'][sel2],x[sel2],
            np.array([q['cases'][2*j]['noun'] for j in sel2]),rng)
        scores={}
        for k,pr in preds.items():
            err=wp[k]-w
            pair=differential(err,ix)
            values=dict(gap=rms(gp[k][sel2]-x[sel2]),M=rms(err[ix]),maxM=float(max(abs(err[ix]))),
                profile=rms(vec((pr-base)[ix])-V[ix]),paired=rms(pair),stable=rms(pair[stable]),
                NP=rms(pair[:,0]),PN=rms(pair[:,1]))
            scores[k]=values
            subgroups.append(dict(frame=key,method=k,distinct=len(sel2),stable_pairs=int(stable.sum()),**values))
        for i in ix:
            table.append(dict(frame=key,case_id=q['cases'][i]['case_id'],noun=q['cases'][i]['noun'],
                order=q['cases'][i]['order'],role=q['cases'][i]['role'],scale=case[i],frame_scale=scales[i],actual=w[i],
                fixed=wp['fixed'][i],template=wp['frame'][i],individual=wp['case'][i]))
        report[key]=dict(scores=scores,frame_scale=float(scales[ix][0]),median_case=float(np.median(case[ix])),
            stable=int(stable.sum()),difference_ci=ci,passed=bool(scores['case']['gap']<=.9*scores['frame']['gap']
              and scores['case']['paired']<=.75*scores['zero']['paired']))
    return dict(frames=report,passed=all(report[k]['passed'] for k in ['old0','old1','A','B'])),table,subgroups

def main(args):
    check_write(ROOT,2**30)
    p,q,sel=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    m.verify()
    need(all(src.inventory(path)==read(path/'index.json')['files'] for path in [CPU,g.D]),'inputs')
    if args.action=='local':
        D.mkdir()
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            host.write(D,*score(q,sel),first=True)
            need(design()[0]==p,'drift')
            idx['state']='completed'
        except BaseException:
            idx.update(error=traceback.format_exc())
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'inventory')
    if args.action=='verify':host.write(D,*score(q,sel),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
