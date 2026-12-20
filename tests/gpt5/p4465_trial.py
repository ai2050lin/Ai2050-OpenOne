"""P4465 second pass. No tuning after the prediction seal. No writes to model files."""
import p4465_predict as p
from p4465_predict import (a,Path,need,np,src,j,c,r,u,m,host,HERE,parent,read,save,file_sha,validate_plan,
    ARMS,METHODS,SCALES,UNIT,BASE,digest,check_write,f64,HUES,rms)
ROOT=BASE/'trial'
D=ROOT/'local'
PLAN=ROOT/'plan.json'
PF=ROOT/'preflight.json'
RULE=p.RULE+(' Observed arm: scale actual single column at all positions. Split prefix and last exactly '
 'at hs35, before any further interaction. Compare M, centered maxima, first-token damage counts, '
 'paired decile recall, baseline-relative and gain. Prediction frozen before observations. '
 'Only main 1792 in primary; trends for 432 cross-family-excluded questions, other strata descriptive. '
 'Secondary diagnose the old swaps without using them to adjust hyperparameters. No adaptive rerun. '
 'Real interventions evaluated on first step, not generating further words, no persistent writes. '
 'Maximum 2700s for this second pass, 6GiB disk.')
def design():
    prior,q,s=p.design()
    idx=read(p.D/'index.json')
    need(idx['state']=='completed' and prior==read(p.PLAN),'predict')
    hashes={k:file_sha(p.D/k) for k in ['index.json','prediction.npz','risk.json','conclusion.json']}
    need(all(v==idx['files'][k] for k,v in hashes.items() if k!='index.json'),'sealed')
    pl=m.base_plan(__file__,[Path(p.__file__),Path(r.__file__),Path(j.__file__),Path(u.__file__),
        HERE/'p4465_tangent.py',HERE/'p4465_rank.py',HERE/'p4465_column.py',HERE/'p4465_outcome.py',
        HERE/'p4462_run.py'],'P4465 全位置真实列缩放、前文分离及冻结颜色风险预报验收',
        '检验方向导数预测单列改动后的实际颜色响应。','全位置预测能通过冻结分数与受损风险门。',
        '预测清单先哈希，后在内存改一列，逐臂还原，较大剂量独立拆分前缀与句末。',
        '低精度、激活饱和、次选色改变、原本不可靠。',RULE,'p4465-trial',2048,q,s,
        dict(layers=list(range(34,41)),readouts=['answer'],batch=8,pad=64,targets=['B34/U9998'],
             boundary='Native B34 down projection at all positions. Prefix or end mixed at hs35.',arms=ARMS),
        dict(sealed=hashes,source=p.REF))
    pl['acquisition']['inputs_sha256']=digest([x['ids'] for x in q['cases']])
    pl['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(pl)
    return pl,q,s
def origin():
    p.verify_data()
    host.reviewed(read(p.PLAN),p.ROOT,read(p.PF)['preflight_id'])
    need(src.inventory(p.D)==read(p.D/'index.json')['files'],'seal check')
def main(args):
    import p4465_column as g, p4465_outcome as h
    p.run_main(args,ROOT,design,g.run,h.score,origin,6)
if __name__=='__main__':main(src.arguments())
