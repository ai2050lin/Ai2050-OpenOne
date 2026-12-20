"""Fixed-color readout check. P4455 natural ablations, P4458 z9998 and P4459 z15391 exchanges."""
import traceback
import p4459_cube as c
import p4455_match as h
from p4459_run import (a,t,np,src,read,need,save,check_write,host,digest,validate_plan,file_sha,parent,
    runtime_identity,color,rms,f64,Path,FRAME,PANELS)
ROOT=c.m.ROOT/'hue'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PREV='4c49c6cc8b795a0c6f04cb9dfab13d538e68cb241afe1a7ba9320a55bce9dc63'
PARENT='cd7cb7efd6eb1670cd879cc2f9371550d9c4d8050140d31b19c456a6f9281339'
UNITS={15391:'brown',9998:'white'}
RULE=('Post-screen descriptive cross-perturbation test only. Candidate colours fixed from archived discovery '
 'weights before opening P4459 arm outcomes. Compare natural KO on 640 old prompts from P4455 and native '
 'transfer-only on 1600 prompts from P4458/9. No GPU. Baseline unrestricted unique top token membership. '
 'For each single native unit, predict the 11-class centered mean-token logit change from its product change '
 'and direct common-scale weights, against zero and single-colour projection of the same slope. Check '
 'most negative empirical colour slope is brown for 15391 and white for 9998. Require that rank, '
 'relative RMS <=.50 and >=10 percent error gain over single-colour for all 4 long frames and both old '
 'KO frames separately. No inference from short. Also report loss rates (not truth), conditional '
 'on baseline selection, KO vs transfer, same-name repeats, and first-token false positives. '
 'Check predicted margin shift at matched same-role same-colour noun pairs: all pairs with same '
 'baseline target hue in both orders on both old frames, no use for selection, report worst-case '
 'guards among other items. Exposed evidence only, local, 300s, 1GiB, no upload.')

def design():
    need(file_sha(h.HERE/'index.json')==PREV and file_sha(c.D/'index.json')==PARENT,'identity')
    p,q,_=c.design()
    scripts=p['analysis']['selection']['scripts'].copy()
    for item in [Path(__file__).resolve(),Path(h.__file__)]:scripts[item.name]=file_sha(item)
    p.update(title='P4459 15391 棕色与 9998 白色的交叉干预核验',
        principle='实测单元乘积变化通过冻结权重预报 11 色中心化得分，对照单色调分。',
        objective='区分固定色偏好与物体事实专属控制。',
        hypothesis='15391、9998 的最负斜率分别在棕与白，原生投影预报能胜过单色调分。',
        alternatives='幅度缩放、整体颜色偏移、下游竞争、近邻共同损伤。',criteria=RULE,
        analysis=dict(method_version='p4459-hue-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(ko=PREV,transfer=PARENT,scripts=scripts,environment=digest(runtime_identity())),
          required_artifact_roles=['case_results']))
    validate_plan(p)
    return p,q

def center(x):
    return x-x.mean(-1,keepdims=True)

def single(s,j):
    w=np.zeros_like(s)
    w[j]=1
    w=center(w)
    return w*(w@s)/(w@w)

def measured(slope,dz,response,j):
    direct=dz[:,None]*slope
    one=dz[:,None]*single(slope,j)
    empirical=dz@response/(dz@dz)
    baseline=rms(response)
    direct_error=rms(response-direct)
    one_error=rms(response-one)
    best=int(empirical.argmin())
    return dict(best=best,relative=direct_error/baseline,one=one_error/baseline,
          target=float(empirical[j]),scale=float(slope[j]),null=baseline,coeff=empirical.tolist(),
          passed=bool(best==j and direct_error<=.5*baseline and direct_error<=.9*one_error))

def score(q):
    hues=q['design']['colors']
    ids=sum(q['design']['choices'],[])
    groups=[[ids.index(i) for i in g] for g in q['design']['choices']]
    def mean(v):return center(np.stack([v[:,ix].mean(1) for ix in groups],1))
    def margin(v,j):
        ix=groups[j]
        return v[:,ix].max(1)-np.delete(v,ix,axis=1).max(1)
    rows=[]
    report={}
    counts=[]
    base,y=c.m.base(q)
    with np.load(c.CPU/'basis.npz') as f:axis=f['axis'];coef=f['coeff']
    with np.load(h.SUB/'natural_b34.npz') as f:old=f64(f['product'][0])
    for unit,hue in UNITS.items():
        j=hues.index(hue)
        slope=center(axis[unit])
        tag='first_in' if unit==15391 else '001'
        need(slope.argmin()==j,'colour identity')
        natural=(y[:640].reshape(80,4,2)==j).all(1)
        pairs=[(i,k,r) for r in (0,1) for i in range(80) for k in range(i+1,80) if natural[i,r] and natural[k,r]]
        for mode in ['ko','transfer']:
            if mode=='ko':
                with np.load(h.HERE/'natural.npz' if unit==15391 else h.SUB/'off.npz') as f:
                    logits=f['raw'].astype(float)
                    new=color(f['scores'],q)
                dz=-old[:,unit]
            else:
                parts=[c.load_data(p,tag) for p in PANELS]
                logits=np.concatenate([v['raw'] for v in parts]).astype(float)
                new=color(np.concatenate([v['scores'] for v in parts]),q)
                dz=np.concatenate([c.m.field(label,source)['product'][:,unit] for label,source,n in PANELS])
            orig=base[:len(logits)]
            delta=margin(logits,j)-margin(orig,j)
            forecast=margin(orig+dz[:,None]*coef[unit],j)-margin(orig,j)
            Y=mean(logits-orig)
            for frame,idx in FRAME.items():
                if mode=='ko' and frame not in ('old0','old1'):continue
                stats=measured(slope,dz[idx],Y[idx],j)
                sr=y[idx]
                changed=new[idx]!=sr
                stats.update(leader=hues[stats['best']],base=int((sr==j).sum()),lost=int(((sr==j)&changed).sum()),
                    other=int(((sr>=0)&(sr!=j)).sum()),other_lost=int(((sr>=0)&(sr!=j)&changed).sum()),
                    gained=int(((sr!=j)&(new[idx]==j)).sum()),worst=float(max(abs(delta[idx]))),
                    worst_pred=float(max(abs(forecast[idx]))),margin_error=rms((forecast-delta)[idx]))
                for g,label in enumerate(hues):
                    w=sr==g
                    counts.append(dict(unit=unit,operation=mode,frame=frame,hue=label,base=int(w.sum()),lost=int((w&changed).sum()),
                        names=len({q['cases'][i]['noun'] for i in idx[w]}),coefficient=stats['coeff'][g],prediction=float(slope[g])))
                stats['pairs']=len(pairs)
                if pairs:
                    def diff(x):
                        view=x[idx].reshape(80,2,2)
                        return np.stack([view[i,:,r]-view[k,:,r] for i,k,r in pairs])
                    stats.update(paired_rmse=rms(diff(forecast-delta)),paired_zero=rms(diff(delta)),
                        distinct=len({i for aa,bb,r in pairs for i in (aa,bb)}))
                report[str(unit)+'_'+mode+'_'+frame]=stats
                for i in idx:
                    r=q['cases'][i]
                    rows.append(dict(unit=unit,operation=mode,frame=frame,case_id=r['case_id'],noun=r['noun'],
                        order=r['order'],role=r['role'],base=hues[y[i]] if y[i]>=0 else 'unresolved',
                        after=hues[new[i]] if new[i]>=0 else 'unresolved',dz=float(dz[i]),observed=delta[i],forecast=forecast[i]))
    need(len(rows)==4480,'coverage')
    return dict(cells=report,passed=all(v['passed'] for k,v in report.items() if not k.endswith('_S'))),rows,counts

def main(args):
    check_write(ROOT,2**30)
    p,q=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(read(h.SUB/'questions.json')==q['cases'][:640] and read(h.HERE/'runtime.json')['snapshot']==q['snapshot'],'source')
    for path in [h.HERE,c.CPU,c.D,t.D,t.OLD_DIR]:
        need(src.inventory(path)==read(path/'index.json')['files'],'inventory')
    for k,v in read(h.D/'index.json')['files'].items():need(file_sha(h.D/k)==v,'base')
    if args.action=='local':
        D.mkdir()
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            host.write(D,*score(q),first=True)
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
    if args.action=='verify':host.write(D,*score(q),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
