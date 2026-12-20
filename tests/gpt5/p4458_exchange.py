"""Real within-object product interchange. All labels only used for scoring."""
import traceback
import p4458_run as source
import p4458_factor as factor
import p4458_metrics as probe
from p4458_run import np
from p4458_run import (Path,BASE,prev,src,read,save,freeze,need,file_sha,digest,check_write,cap,
                       host,f64,color,validate_plan,runtime_identity,parent,raw,rows,T,TRAIN,INDICES,fit,new,end)
from p4455_scores import margin,rms
from shared.dist_protocol.mechanism_trace import GpuLease

ROOT=source.ROOT/'exchange'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
HERE=Path(__file__).resolve().parent
REF='99ebf88407b5bce6d0466fbd24aa9f36907d80d24d3687fa956cae73b81c4e62'
PANELS=[('old',prev.D/'evaluation',640),('new',new.D/'test',640),('ending',end.D,320)]
ARMS=['base','sham','one','other15','top16','cal16','ctrl0','ctrl1','all']
RULE=('Post-screen intervention on 1600 exposed food rows, same 80 names across five phrasings, last position only. '
 'No known colour in prompt. Swap B33 down-projection inputs between interior and exterior of the very same '
 'name/order/frame with identical lengths and spans. Primary top16 by worst signed standardized part separation '
 'on 12 non-test names, neither B frame selected. Compare single, remaining 15, B-long calibrated 16, two disjoint '
 'sets selected for near-matched RMS part writes from the less role-selective half of the 17408 products, '
 'then scaled to match actual L2 vector change of top16 per row within 2 percent. Controls may extrapolate. '
 'Swap all products as reference, not a claim that the group acts alone. Check exact replay of baseline and '
 'sham states and scores. Test whether top16 changes actual downstream colour competition: on originally unique '
 'and distinct first-token colours, use D=outer answer margin (own minus paired hue) plus inner own margin, '
 'each based on maximum raw token per original class. S=sum D*(D-D_arm)/sum D^2. Require >=10 eligible pairs in '
 'each order, calibrated controls, s>=.10 and .05 above both absolute controls in each adequately powered '
 'frame separately; S short is descriptive only with 5 and 2 eligible. Require all four long frames to pass. '
 'Also report per order, loss and real donor hits, control damage, and same-frame equal-colour rows. '
 'Secondary: all natural rows, part contrast in B34 up 9998, product and white score M (centered per order and '
 'uncentered). Check path prediction via frozen direct coefficients. Test tag recovery vs actual intervention, '
 'not sufficiency for knowledge or editing. Bootstrap by name 2000 seed 4458 for aggregate s. Single Qwen3-14B '
 'CUDA BF16 SDPA 8x64 seed4440. Free GPU 12GiB, RAM and commit 9GiB, disk 5GiB, cap 1800s. No registration or upload.')

def design():
    need(file_sha(factor.D/'index.json')==REF,'parent')
    p=factor.design()
    q=read(new.D/'test/questions.json')
    q=dict(q,cases=rows()[:1600])
    for a,r in zip(q['cases'][::2],q['cases'][1::2]):
        need(a['role']==0 and r['role']==1 and len(a['ids'])==len(r['ids']) and
             all(a[k]==r[k] for k in ['noun','order','form','pos','spans']),'alignment')
        need(all(u==v or j in a['spans']['P'] for j,(u,v) in enumerate(zip(a['ids'],r['ids']))),'part only')
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__).resolve(),HERE/'p4458_exchange_cuda.py',HERE/'p4458_exchange_score.py',*fit.b.SCRIPTS]:
        scripts[path.name]=file_sha(path)
    p.update(title='P4458 B33 第 6530 号与部位单元组的原模型因果互换',
       hypothesis='互换 16 个原生部位单元比同幅对照显著降低内外原答颜色间距。',
       objective='检验跨物体部位信号是否进入颜色竞争与 B34 第 9998 号单元。',
       principle='同名同长度同次序内外互换，等幅负对照和全部互换参考。',
       alternatives='高可读但作用弱、偏好白词、分散或相消。',criteria=RULE,
       dataset=dict(id='p4458-parts-1600',revision='v1',case_count=1600,content_sha256=digest(q),
        questions_file_sha256=digest(q),exposure='All exposed. Intervention not a blind evaluation.',
        split_manifest_sha256=digest([r['case_id'] for r in q['cases']])),
       analysis=dict(method_version='p4458-exchange-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
        selection=dict(parent=REF,scripts=scripts,arms=ARMS,parents=source.identity()),required_artifact_roles=['case_results','native_field']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),inputs_sha256=digest([r['ids'] for r in q['cases']]),
        questions_file_sha256=digest(q),capture=dict(layers=list(range(33,41)),targets=['B33/U6530','B34/U9998'],
        boundary='B33 native products, last position only, paired reversal with equal length.',readouts=['answer'],
        batch=8,pad=64,arms=ARMS))
    validate_plan(p)
    return p,q

def choose():
    with np.load(factor.D/'probes.npz') as f:
        top=f['hold_single_ids']
        other=f['cal_single_ids']
        ix=f['hold_single_train']
    x=f64(raw('natural_b33.npz')[ix])
    with np.load(prev.D/'weights.npz') as f:norm=f['n33']
    effect=np.sqrt(np.mean((x[::2]-x[1::2])**2,axis=0))*norm
    order=factor.ranking(x,[np.arange(i,i+24) for i in range(0,len(ix),24)])[0]
    need(np.array_equal(order[:16],top) and top[0]==6530,'selection')
    pool=order[8704:]
    eligible=(effect>0)&np.isin(np.arange(len(effect)),pool)&~np.isin(np.arange(len(effect)),other)
    control=np.zeros((2,16),int)
    for k in np.argsort(-effect[top],kind='stable'):
        for j in range(2):
            d=np.abs(np.log(np.maximum(effect,1e-12)/effect[top[k]]))
            u=int(np.where(eligible,d,np.inf).argmin())
            need(eligible[u],'control')
            control[j,k]=u
            eligible[u]=False
    return dict(top16=top.tolist(),one=[int(top[0])],other15=top[1:].tolist(),cal16=other.tolist(),
                ctrl0=control[0].tolist(),ctrl1=control[1].tolist(),training_ratio=(effect[control]/effect[top]).tolist())

def calibrated(bits,cols,sel):
    def pair(arm):
        x=f64(bits[:,sel[arm]])
        shift=x[np.arange(len(x))^1]-x
        size=np.linalg.norm(shift@cols[arm],axis=1)
        return x,shift,size
    _,_,target=pair('top16')
    need(np.min(target)>0,'target norm')
    out=dict(target=target)
    for key in ['ctrl0','ctrl1']:
        x,dx,ref=pair(key)
        need(np.min(ref)>0,'control norm')
        gain=target/ref
        v=cap.to_bits(x+dx*gain[:,None])
        out[key]=v
        out[key+'_gain']=gain
        out[key+'_ratio']=np.linalg.norm((f64(v)-x)@cols[key],axis=1)/target
    return out

def main(args):
    import p4458_exchange_cuda as engine
    import p4458_exchange_score as scoring
    check_write(ROOT,5*2**30)
    p,q=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    source.verify_data()
    need(src.inventory(factor.D)==read(factor.D/'index.json')['files'],'selector data')
    sel=choose()
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'questions.json',q)
                save(D/'selection.json',sel)
                engine.run(q,sel)
                host.write(D,*scoring.score(q,sel),first=True)
                need(design()[0]==p,'plan drift')
                idx['state']='completed'
            except BaseException:
                idx['error']=traceback.format_exc()
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(D))
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D) and read(D/'selection.json')==sel,'inventory')
    if args.action=='verify':host.write(D,*scoring.score(q,sel),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
