"""P4464. Single-field only. Reciprocal alias and independent same-colour organism exchange."""
import csv,os,traceback
from collections import defaultdict
import p4464_input as u
from p4464_input import (r,m,c,a,src,host,cap,Path,need,np,parent,HERE,save,file_sha,read,check_write,
    validate_plan,runtime_identity,digest,GpuLease,color,f64,rms,margin,HUES,prev)
from p4462_run import NINE
ROOT=m.ROOT/'cross'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
ARMS=['base','unit','matched','nine','mlp','residual','all']
CLAMP=['att36','mlp36','att39','mlp39']
RULE=('CPU preselection and CUDA BF16 development only, no parameter change. Natural all-16 failed, '
 'no dual field editing. Test ONLY the single fields stable in all 8 main prompts. Two panels, '
 'no margin selection: exchange name within species and same-field same-colour between species '
 'per name type, paired by digest within hue and field dropping odd last. Each row in both '
 'directions, repeated observations. Preserve recipient prefix. Matched norm theoretical down-proj '
 'control at 15391 for 9998 single product change (not a natural donor control). Compare the 9, '
 'whole write, whole residual and both; exact consistency by recomputing donor MLP. '
 'Primary compare both panels separately pooled across stable colours and for both orders. '
 'Y=M white vs strongest nonwhite, V centred 11 maxima. Require all arm positive control '
 'RMS relative errors <=.25 on both outcomes (do not divide if denominator <.25), before interpreting '
 'source transfer of any component at same thresholds. Require no lost top1 for protection. '
 'Modulation distinct: for 9998 require RMS change of M >=.25 and >=2x matched control in each panel/order; '
 'check theoretical control norm actual coefficient relative RMS error <=.02. Record losses of reference '
 'even when no transfer. Report four cell M interaction, each field separately and reference white. '
 'Test blocking only either MLP or attention at B36/B39 for 9998 using exact recipient activations. '
 'Compensation candidate if clamped M RMS >=1.25x free and more top1 lost per panel/order. '
 'Downstream free outside clamp. First step only. No new confirmations or persistence. '
 'Reconstruct missing pre-B34 prefix in batch8 pad64; require exact replay all natural '
 'checkpoints, final scores (64-row reduction), products and first logits; budget 2700s 6GiB disk.')
def panel(q):
    rows=q['cases']
    with (r.D/'pairs.csv').open(encoding='utf-8-sig') as f:species=list(csv.DictReader(f))
    strata=defaultdict(list)
    pairs=[]
    for idx,x in enumerate(species):
        if x['stage']!='main':continue
        for j,field in enumerate(['flower','fruitseed']):
            if x[field+'_ok']!='True':continue
            start=idx*16+j
            need(rows[start]['field']==field and rows[start]['symbol']==x['symbol'],'field')
            strata[field,x[field]].append(start)
            for shift in range(0,8,2):pairs.append(['alias',start+shift,start+shift+8])
    for pool in strata.values():
        pool=sorted(pool,key=lambda i:digest([4464,'same',rows[i]['symbol']]))
        for x,y in zip(pool[::2],pool[1::2]):
            for h in range(0,16,2):pairs.append(['species',x+h,y+h])
    need(len(pairs)*2==744,'single-field support')
    ith=[];groups=[]
    for g,i,j in pairs:
        x,y=rows[i],rows[j]
        need(all(x[k]==y[k] for k in ['gold','field','form','order','stage']) and
             ((g=='alias')==(x['symbol']==y['symbol'])==(x['name']!=y['name'])),'panel')
        ith.extend([i,j]);groups.extend([g,g])
    return dict(indices=ith,groups=groups)
def design():
    q=c.prior()
    sel=panel(q)
    p=m.base_plan(__file__,[Path(r.__file__),Path(c.__file__),Path(u.__file__),HERE/'p4462_run.py',
        HERE/'p4464_cross_cuda.py',HERE/'p4464_cross_score.py'],'P4464 单部位双向互换与 B34 残差写入交叉，检验 9998 和后层',
        '双名称稳定的同一颜色事实，区分单项调分和来源信息传递。','B34 的 9998 单项交换既可调分又能单独传递来源读数。',
        '只用单部位八问全部稳定的开发组，固定接收者前缀。','少量同色样本、模型竞争与后续修正。',RULE,
        'p4464-cross',len(sel['indices']),q,sel,dict(layers=list(range(34,41)),readouts=['answer'],
        arms=ARMS+CLAMP,batch=8,pad=64,targets=['B34/U'+str(x) for x in NINE],
        boundary='After-attention residual and full write at B34, subsequent layer responses.'),
        dict(natural=file_sha(r.D/'index.json'),selection=digest(sel)))
    p['acquisition']['inputs_sha256']=digest([q['cases'][i]['ids'] for i in sel['indices']])
    p['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(p)
    return p,q,sel
def main(args):
    import p4464_cross_cuda as gpu
    import p4464_cross_score as sc
    check_write(ROOT,6*2**30)
    p,q,sel=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    c.verify_data()
    need(read(r.D/'main_gate.json')['passed'],'behaviour')
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            os.environ['AI2050_TEST_WORK_DIR']=str(D)
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'selection.json',sel)
                gpu.run(q,sel)
                host.write(D,*sc.score(q,sel),first=True)
                need(design()[0]==p,'drift')
                idx['state']='completed'
            except BaseException:
                idx.update(error=traceback.format_exc())
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(D))
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'run')
    if args.action=='verify':host.write(D,*sc.score(q,sel),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
