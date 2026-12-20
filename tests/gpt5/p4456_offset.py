"""Post-opening CPU stress test. Compare the B34 intervention with uniform white score changes."""
import json,traceback
import p4456_birds as t
from p4456_basis import (src,np,read,prev,need,save,check_write,file_sha,validate_plan,digest,
                          runtime_identity,Path,f64,parent,rms,margin)
ROOT=t.ROOT/'offset'
D=ROOT/'local'
PF=ROOT/'preflight.json'
REF='509c9d7351594993202ad5ad6db862d9dbe08144a40e988c984ca8e929f16a0c'
RULE=('Post hoc stress test on exposed 256 bird rows. No GPU, no fitting to bird results except an explicit '
      'optimistic constant bound. Compare actual knockout delta M with zero, uniform white logit offset '
      'learned by least squares on P4455 food discovery (192), and the published P4455 product predictor. '
      'Primary descriptive target RMSE at least 25% below frozen constant overall and in each frame. '
      'Within same bird/frame/order predict paired delta_M gap vs 0 and require the same gain. '
      'Report deviations and sign disagreements separately. Count 11-colour winners based only on max score '
      'among 48 saved tokens, tie if classes tie. A change in the winning nonwhite class when KO wins nonwhite '
      'cannot be recovered by any white-only change: report this lower bound and actual full-vocabulary examples. '
      'Labels are used only for checks, no candidate selection. Not an edit or independent confirmation. '
      'Save inventory, CPU below 2min, disk below 16MiB. No upload or registration.')

def design():
    need(file_sha(t.D/'index.json')==REF,'parent')
    old=read(t.PLAN)
    scripts={p.name:file_sha(p) for p in [Path(__file__).resolve(),Path(t.__file__).resolve(),*t.b.SCRIPTS]}
    p=dict(old,title='P4456 白色统一调分与 9998 真实关闭的偏差',
      objective='区分全体共同偏好、单元乘积和物体内两部位的差异。',
      hypothesis='食物发现组的冻结乘积预测在鸟类上优于统一调分，涵盖同一物种的部位差。',
      alternatives='常量调分，随题变化的白色偏移，非白候选内部竞争。',principle='48 个原始分数重算，不接触模型。',
      criteria=RULE,analysis=dict(method_version='p4456-offset-v1',code_sha256=digest(scripts),
          scoring_sha256=digest(RULE),selection=dict(scripts=scripts,parent=REF,food=t.b.PARENT,
          runtime=digest(runtime_identity())),required_artifact_roles=['case_results']))
    need(validate_plan(p)[0]==validate_plan(old)[0],'acquisition')
    return p

def winner(a):
    j=a.argmax(1)
    return np.where((a==a.max(1)[:,None]).sum(1)==1,j,-1)

def evaluate():
    folder=t.D/'test'
    q=read(folder/'questions.json')
    labels=q['design']['colors']
    w=labels.index('white')
    tok=q['design']['choices']
    ids=sum(tok,[])
    def raw(path):
        with np.load(path,allow_pickle=False) as z:return z['raw'].astype(float)
    def byclass(x):
        return np.stack([np.max(x[:,[ids.index(j) for j in cls]],1) for cls in tok],1)
    train=prev.D/'discovery'
    dt=margin(raw(train/'off.npz'),q)-margin(raw(train/'base.npz'),q)
    need(len(dt)==192 and prev.questions()['design']==q['design'],'calibration identity')
    constant=float(dt.mean())
    a,c=read(prev.D/'conclusion.json')['linear']
    base=raw(folder/'base.npz')
    off=raw(folder/'off.npz')
    ma,mb=[margin(x,q) for x in [base,off]]
    y=mb-ma
    with np.load(folder/'base.npz') as z:product=f64(z['product'])
    cases=q['cases']
    need(len(cases)==len(y)==256 and all(x['item']==r['item'] and x['gold']!=r['gold']
        and x['order']==r['order'] and x['form']==r['form'] for x,r in zip(cases[::2],cases[1::2])),'pairing')
    ix=np.array([r['form'] for r in cases])
    estimators=dict(zero=y*0,uniform=y*0+constant,product=a-c*product,oracle_mean=y*0+y.mean())
    before=byclass(base)
    after=byclass(off)
    actual=winner(after)
    backup=before.copy()
    backup[:,w]=-np.inf
    second=winner(backup)
    impossible=(actual>=0)&(actual!=w)&(second!=actual)
    def name(v):return labels[int(v)] if v>=0 else 'tie'
    with np.load(folder/'off.npz') as z:full=t.color(z['scores'],q)
    need(np.all((full<0)|(actual==full)),'full vocabulary')
    out=[dict(case_id=r['case_id'],noun=r['noun'],part=r['phrase'],base_M=ma[i],off_M=mb[i],
        delta=y[i],z=product[i],other_before=name(second[i]),off=name(actual[i]),strict_off=bool(full[i]>=0),
        impossible=bool(impossible[i])) for i,r in enumerate(cases)]
    result=dict(scope=RULE,constant=constant,coef=[a,c],oracle=float(y.mean()),frames={})
    for f in [-1,0,1]:
        mask=(ix==f) if f>=0 else ix>=0
        good=mask&impossible
        frame=dict(n=int(sum(mask)),impossible=int(good.sum()),strict_impossible=int((good&(full>=0)).sum()),
             nonwhite=int((mask&(actual>=0)&(actual!=w)).sum()),methods={})
        for k,pred in estimators.items():
            error=(pred-y)[mask]
            adjusted=before.copy()
            adjusted[:,w]+=pred
            win=winner(adjusted)
            need(not np.any((win==actual)&impossible),'unreachable')
            frame['methods'][k]=dict(rmse=rms(error),paired_rmse=rms(error[::2]-error[1::2]),
                winner_match=int(((win==actual)&mask).sum()),sign_match=int(((np.sign(ma+pred)==np.sign(mb))&mask).sum()))
            if f==-1:
                for i,row in enumerate(out):
                    row[k+'_shift']=float(pred[i])
                    row[k+'_winner']=name(win[i])
        result['frames'][str(f)]=frame
    for m in ('rmse','paired_rmse'):
        result[m+'_pass']=all(s['methods']['product'][m]<=.75*s['methods']['uniform'][m]
                              for s in result['frames'].values())
    return result,out

def main(args):
    check_write(t.ROOT,16*2**20)
    p=design()
    if args.action=='check':return t.host.preflight(p,ROOT,args.token_file)
    t.host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(t.inventory()==read(t.D/'index.json')['files'],'bird data')
    if args.action=='local':
        D.mkdir()
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            result,tab=evaluate()
            save(D/'conclusion.json',result)
            src.write_csv(D/'cases.csv',tab)
            with (D/'case_results.jsonl').open('x',encoding='utf8') as f:
                for r in tab:print(json.dumps(r,ensure_ascii=False),file=f)
            need(p==design(),'plan drift')
            idx['state']='completed'
        except BaseException:
            idx['error']=traceback.format_exc()
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and src.inventory(D)==idx['files'],'integrity')
    result,tab=evaluate()
    need(read(D/'conclusion.json')==result and tab==[json.loads(i) for i in
        (D/'case_results.jsonl').read_text(encoding='utf8').splitlines()],'reread')
    src.write_csv(D/'cases.csv',tab)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
