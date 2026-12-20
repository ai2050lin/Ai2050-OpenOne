"""Supplement P4454. Defined in response to pre-outcome RMS-matching failure.
Original four-control gate remains failed. This is a separate exploratory comparison.
"""
import p4454_contract as c
from p4454_contract import (np,cap,file_sha,read,need,BASE,Path,digest,runtime_identity,validate_plan)
ROOT=c.OUT/'follow'
PLAN=ROOT/'plan.json'
PF=ROOT/'preflight.json'
DEST=ROOT/'local'
INDEX='d527a762e6cd7b6ab9baa4f5a4224dc060dce717f7330162b9bf4b3f9de3f97a'
ALT=(7339,15287)
ALL=(9998,*ALT)
NAMES=['base','repeat_off','off7339','off15287','drop3','keep9998','keep7339','keep15287','gate','up','both']
RULE=('Exploratory follow-up to P4454. Group-external natural controls failed the 0.8..1.25 norm match. '
      'Keep the original failure. Include ALL individually matched units from all 17408 based on unchanged '
      'baseline norm on first 160 named part rows. These are 7339 and 15287, both among the old 51. '
      'At last cue only: natural zeroing each, triple zero and individual rescues, plus exchange post-SiLU gate, '
      'up, or both of 9998 between skin/flesh with same noun frame wording and order. '
      'Anonymous and whole unchanged under exchange. No use of labels. '
      'Reuse full saved B34 input, BF16 SDPA CUDA B34..B39. Repeat exact base and off, '
      'all 6 output states and full 16 summary and 48 token scores. Verify exchanged products and prefix. '
      'Same old primary contrasts. Explore if projected off loss > each of two matched-control absolute movements +0.25; '
      'restore 9998 in triple > alternatives +0.25 and >=half of isolated off loss. No original gate override. '
      'Compare functional substitution: red-minus-white signed movement from swapping only gate, only up and both. '
      'For fixed pair compare intervention movement to both-swap movement, report interaction and sign. '
      'Across 320 named part rows report RMS distance to both-swap and weaker/stronger by each condition. '
      'Separate causal effect of the imposed state from identity and storage. '
      'No other model. 1200s, 1 GiB disk, 12GiB GPU free and 9GiB RAM/commit.')

def design():
    need(file_sha(c.PLAN)=='f2966d236439e16f24c03d51cdd8292fc2df679e38a5fc0cd30d205da55649d7'
         and file_sha(c.DEST/'index.json')==INDEX,'initial identity')
    p=read(c.PLAN)
    script=c.HERE/'p4454_follow.py'
    code=[Path(__file__).resolve(),script,*c.CODE]
    scripts={f.name:file_sha(f) for f in code}
    need(all(file_sha(f)==p['analysis']['selection']['scripts'][f.name] for f in c.CODE),'base code')
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=file_sha(script),environment_sha256=digest(runtime_identity()),
        capture=dict(boundary='Last token paired 9998 branch substitution and matched ablation from saved B34 prefix.',
                     targets=[f'B34/U{i}' for i in ALL],layers=list(range(34,41)),readouts=['answer'],arms=NAMES,
                     batch=8,pad=64,input_parent=INDEX))
    p.update(title='P4454 同层全部等幅单元检验与 9998 门值、上投影替换',
        hypothesis='9998 的作用超过两个自然幅度可比单元且可在三单元关闭后选择性救回。',
        principle='同一原模型前缀，冻结同层对照和同物两部位交叉的因子替换。',
        alternatives='自然幅度差、备份单元、门控和上投影的联合效应、格式选择。',
        criteria=RULE,analysis=dict(method_version='p4454-matched-factor-v1',code_sha256=digest(scripts),
          scoring_sha256=digest(RULE),selection=dict(scripts=scripts,original=INDEX,controls=list(ALT),arms=NAMES),
          required_artifact_roles=['native_field','case_results']))
    validate_plan(p)
    return p

def prescriptions(q):
    rows=q['cases']
    with np.load(c.DEST/'natural_b34.npz',allow_pickle=False) as z:
        a,b,product=[z[k][0] for k in ('gate','up','product')]
    sel=[i for i,r in enumerate(rows[:248]) if r['item']>=0 and r['role']<2]
    with np.load(c.DEST/'columns.npz',allow_pickle=False) as z:
        energy=z['norm']*np.sqrt(np.mean(cap.as_float(product[sel]).astype(float)**2,axis=0))
    ratio=energy/energy[9998]
    need(set(np.where((ratio>=0.8)&(ratio<=1.25))[0])==set(ALL),'match set changed')
    index={(r['item'],r['form'],r.get('role_form',r['form']),r['order'],r['role']):i for i,r in enumerate(rows)}
    donor=[index[o,f,t,order,1-role] if o>=0 and role<2 else i for (o,f,t,order,role),i in index.items()]
    need(len(donor)==416 and sum(j!=i for i,j in enumerate(donor))==320
         and all(donor[j]==i for i,j in enumerate(donor)),'paired exchange')
    gate=a[:,9998]
    up=b[:,9998]
    changed={}
    for name,cols in [('base',[]),('repeat_off',[9998]),('off7339',[7339]),('off15287',[15287]),
        ('drop3',ALL),('keep9998',ALT),('keep7339',[9998,15287]),('keep15287',[9998,7339])]:
        v=product[:,ALL].copy()
        for col in cols:v[:,ALL.index(col)]=0
        changed[name]=v
    for name in ('gate','up','both'):
        v=product[:,ALL].copy()
        g=gate[donor] if name!='up' else gate
        u=up[donor] if name!='gate' else up
        v[:,0]=cap.to_bits(cap.as_float(g)*cap.as_float(u))
        changed[name]=v
    need(np.array_equal(changed['both'][:,0],product[donor,9998]),'factor identity')
    return product,gate[donor],up[donor],changed,donor,{str(i):float(ratio[i]) for i in ALL}
