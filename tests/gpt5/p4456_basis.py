"""P4456 primary. Group selection strictly from the 24 P4455 discovery names."""
import p4455_panel as prev
import p4455_run as last
from p4455_panel import (src,c,read,save,file_sha,digest,need,np,Path,parent,cap,check_write,freeze,BASE,
                         validate_plan,Client,runtime_identity)
from p4455_scores import f64,groups,contrasts,share,rms,color,margin,paired_share
ROOT=BASE/'p4456'
PLAN=ROOT/'plan.json'
PF=ROOT/'preflight.json'
D=ROOT/'local'
PARENT='b54250950e9b470fc942403870bb8c0d1a599af6408832e1bc89bb13359a47cd'
SCRIPTS=[Path(__file__).resolve(),*[c.HERE/('p4456_'+k+'.py') for k in ['run','metrics','cuda']],*prev.SCRIPTS]
ARMS=['base','sham','p16','p64','odd','even','positive','p512','negative','joint','match0','match1',
      'equal0','equal1','large','restore','only']
RULE=('Same exposed P4455 evaluation prompts. Local exploratory group intervention. No model edits, upload or registration. '
      '24 discovery names ONLY to select B33 products, reuse exact pre-B33 tensors on remaining 80 x 8, no B0..32 replay. '
      'Rank 17408 B33 products by signed mean-centered role covariance with B34 U9998 up weighted by frozen direct path a. '
      'Select top 128 as primary; 16,64,512, odd/even and bottom 128 for scale and cancellation, joint top and bottom. '
      'Two disjoint nearest log energy groups outside top/bottom128, greedily pair by descending discovery RMS(z)*norm(down). '
      'Compare natural knockouts and remove same directions after matching true pre-round residual norm per prompt; '
      'large = 128 largest discovery RMS x column norms. No new candidate selection from held responses. '
      'Exact original base states B34..39, 16 scores, 48 logits and exact sham. Check unchanged earlier positions. '
      'Require norm-matched arms: all dose ratios [0.98,1.02], ordinary pairs within [0.8,1.25] in >=90% matched units; '
      'both frames centered paired loss of u >=.15, > each abs equal or natural matched share by .05; '
      'report largest-energy and alternate rankings separately. Split KO effects additivity on u and M. '
      'M=max white token logit - max other colour token. Closure of positive128 via up: require in EACH frame RMS delta M '
      '>=.25, restoring only up after KO and moving only changed up onto intact baseline each leave <=50% of RMS delta M. '
      'Report first-token changes separately including ties and noncolours, conditional on base colour. '
      'Reconstruct B31,32,33 and B34 contributions projected at same frozen discovery scale; compare and retain residual. '
      'Matched-name descriptive pairs: strict white, same part/frame/order, nearest M within .5, greedy disjoint within cell. '
      'For P4455 off effect use its frozen z rule and baseline M, for B33 predict u decrement with summed direct terms; '
      'evaluate differences within pairs; compare zero RMSE and ties; >=20 pairs and 12 names and >=25% lower RMSE '
      'for informative beyond-role prediction. Not a test for identifying a stored fact. '
      'Single Qwen3-14B CUDA BF16 SDPA seed 4440; up to 1800s on one GPU; 4 GiB disk, 12 GiB free VRAM, 9 GiB RAM and commit.')
def design():
    need(file_sha(prev.D/'index.json')==PARENT and file_sha(prev.PLAN)=='70a329093c56e5391bae5ab5db108920c1e5f230037a004d173c58a829349e37','P4455 identity')
    panel=prev.questions()
    q=dict(panel,cases=panel['cases'][192:])
    scripts={f.name:file_sha(f) for f in SCRIPTS}
    p=prev.plan(panel)
    p.update(title='P4456 B33 组合干预与 9998 上投影的同色分差',
       objective='验证跨单元累积能否解释 9998 部位差和白色损伤，区分幅度、方向与部位。',
       principle='冻结发现组正负贡献和同幅对照，按原模型真实因果恢复上投影并审计残差。',
       hypothesis='关闭前 128 项显著削弱 u 的物体部位差，恢复 9998 上投影能救回大部分白色优势变化。',
       alternatives='大范数扰动、分散贡献、其他门或并行读出路径、首词基线领先差。',criteria=RULE,
       dataset=dict(id='p4455-exposed-behaviour',revision='v1',case_count=640,content_sha256=digest(q),exposure='Previously seen. No blind test.',
        questions_file_sha256=digest(q),split_manifest_sha256=digest([(r['case_id'],r['stage']) for r in q['cases']])),
       analysis=dict(method_version='p4456-covariance-group-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
        selection=dict(parent=PARENT,scripts=scripts,arms=ARMS,K=128),required_artifact_roles=['case_results','native_field']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts['p4456_run.py'],
        inputs_sha256=digest([r['ids'] for r in q['cases']]),questions_file_sha256=digest(q),environment_sha256=digest(runtime_identity()),
        capture=dict(layers=list(range(33,41)),targets=['B34/U9998'],readouts=['answer'],arms=ARMS,batch=8,pad=64,
          boundary='B33 native MLP group intervention at last prompt position, all indices frozen by P4455 discovery rule. Natural prefix retained.'))
    validate_plan(p)
    return p,q

def select(z,u,a,norm):
    coef=a*share(contrasts(groups(z)),contrasts(groups(u)))
    mag=np.sqrt((z*z).mean(0))*norm
    ix=np.argsort(-coef,kind='stable')
    need(len(ix)==17408 and coef[ix[511]]>0 and coef[ix[-128]]<0,'ranking')
    pos=ix[:128]
    neg=ix[::-1][:128]
    result=dict(positive=pos,p16=pos[:16],p64=pos[:64],odd=pos[::2],even=pos[1::2],p512=ix[:512],
                negative=neg,joint=np.r_[pos,neg],large=np.argsort(-mag,kind='stable')[:128])
    free=mag>0
    free[result['joint']]=False
    order=np.argsort(-mag[pos],kind='stable')
    log=np.log(np.maximum(mag,1e-40))
    matched=np.empty((2,128),int)
    for rank in order:
        for j in range(2):
            unit=np.where(free,abs(log-log[pos[rank]]),np.inf).argmin()
            matched[j,rank]=unit
            free[unit]=False
    result.update(match0=matched[0],match1=matched[1])
    ratios=mag[matched]/mag[pos]
    return dict(indices={k:v.tolist() for k,v in result.items()},
       predicted={k:float(coef[v].sum()) for k,v in result.items()},ratios=ratios.tolist(),
       calibrated=[float(np.mean((r>=.8)&(r<=1.25))) for r in ratios]),coef,mag

def freeze_set():
    path=prev.D/'discovery'
    with np.load(path/'natural_b33.npz') as a,np.load(path/'natural_b34.npz') as b,np.load(prev.D/'weights.npz') as w:
        z=f64(a['product'][0])
        u=f64(b['up'][0,:,9998])
        sel,coef,mag=select(z,u,w['a33'],w['n33'])
        return sel,coef,mag,{k:w[k] for k in w.files}

def scaled(raw,weights,group):
    """Calibrate each actual BF16 intervention against the unrounded vector of the main knockout."""
    pos=group['positive']
    def norm(v,ix):
        return np.linalg.norm(v@weights[ix],axis=1)
    amp=norm(f64(raw[:,pos]),pos)
    need(min(amp)>0,'zero reference dose')
    doses={'positive':amp}
    changes={}
    for k in ['match0','match1']:
        ix=group[k]
        z=f64(raw[:,ix])
        size=norm(z,ix)
        need(min(size)>0,'zero control dose')
        factor=amp/size
        v=cap.to_bits(z*(1-factor[:,None]))
        name='equal'+k[-1]
        changes[name]=v
        doses[k]=size
        doses[name]=norm(z-f64(v),ix)
    return changes,doses

def baseline(paths,n):
    """Raw states 0..33 projected along frozen pre-normalization up direction."""
    with np.load(prev.D/'weights.npz') as w:axis=w['scale']*w['w']*w['gamma']
    parts=[]
    for start in range(0,34,8):
        with np.load(paths/f'states_{start:02d}.npz') as st:
            parts.append(f64(st['states'][:min(8,34-start),:,-1])@axis)
            if start==32:
                with np.load(paths/'before_b33.npz') as h:need(np.array_equal(st['states'][1,:,-1],h['hidden'][:,-1]),'B33 input')
    history=np.concatenate(parts).T
    need(history.shape==(n,34),'boundaries')
    return history
