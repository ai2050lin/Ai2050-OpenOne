"""A sourced cross-domain challenge, fixed before any bird responses. One CUDA Qwen3 snapshot."""
import csv,json,traceback,re
from tokenizers import Tokenizer
import p4456_run as host
import p4456_basis as b
from p4456_basis import (prev,c,src,Path,parent,cap,np,read,save,freeze,digest,file_sha,check_write,
                         validate_plan,runtime_identity,need,margin,color,rms,f64,baseline)
from shared.dist_protocol.mechanism_trace import GpuLease
ROOT=b.ROOT/'birds'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF=c.HERE/'p4456_references.tsv'
ARMS=['base','sham','off','off15391','positive','negative','joint','equal0','equal1','large','restore','only']
ORIG='ba7fd2609889af6eccb4cc5dc2455e95471186959e3a1a98df4264c44b15b4f8'
RULE=('Novel material relative to this candidate: 8 bird species calibration only, then 32 disjoint species. '
      'Two sourced contrasting parts per adult plumage condition, two prompt frames, two orders, no answer labels. '
      'No fresh feature selection. Freeze existing food B33 groups and B34 units before any bird evaluation. '
      'Run pilot baseline and sham; require >=.55 strict hue each frame, >=.35 reference match overall and at least '
      '4 originally correct white and 4 originally correct other; otherwise stop before test. Apply same gate test separately. '
      'No tuning after viewing held species. Report all rows and per-species macro conditional losses. '
      'B34 KO hypothesis: in original reference-correct cohorts, white loss minus other loss >=.20, '
      'positive in both frames, paired species resample lower percentile >0 (4000 seed 4456), >=12 species per colour class. '
      'Report 15391 effect and energy separately; if energy ratio outside [0.8,1.25] or white excess vs control <.10, '
      'do not claim matched B34 selectivity. Include all white/other model choices, truth coverage and rescues. '
      'B33 group transfer hypothesis distinct from previous centered statistic: for all species, orient each natural '
      'contrast d=up(nonwhite reference part)-up(white reference part), report mean and uncentered '
      'sum d*(d-d_arm)/sum d^2 in each frame, with paired raw effects. '
      'Require each frame positive128 loss fraction >=.15 and .05 above both abs real dose controls; '
      'each realized equal-dose ratio in [0.98,1.02] per prompt. Evaluate reference labels only for scoring. '
      'Report negative group and joint, direct predicted decrement and error vs zero; compare large-energy alternative. '
      'Keep full M mediation threshold: RMS shift>=.25 and restoration residual plus isolation error each <=50% in both. '
      'Separate exact additive accounting for fixed projection through B30, B31/B32/B33 attention+MLP, B34 and scale. '
      'Uncertainty is at bird level; colour/part association and heterogeneous labels confound storage. '
      'No claim of species fact localisation. No weight edit, upload or registration. CUDA BF16 SDPA seed 4440. '
      'Two sequential stages, each <=1800s, total <=3600 s; >=12 GiB GPU free, 9 GiB RAM and commit, 6 GiB disk.')
def questions():
    panel=prev.questions()
    snap=panel['snapshot']
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    with REF.open(encoding='utf8') as f:items=list(csv.DictReader(f,delimiter='\t'))
    need(len(items)==len(set(r['species'] for r in items))==40,'species')
    need(not {r['species'].lower() for r in items}.intersection(r['noun'].lower() for r in panel['cases']),'novel')
    colours=panel['design']['colors']
    rows=[]
    templates=[
       ('Give the typical color of the requested part of this bird in one English word.\n','Bird','Part'),
       ('For the bird specified below, give the usual color of the indicated region in one English word.\n','Species','Region')]
    for i,r in enumerate(items):
        need('allaboutbirds.org/guide/' in r['source'] and r['reference'] in colours and r['reference']!='white','reference')
        subject=r['condition']+' '+r['species']
        if ' in ' in r['condition']:
            front,region=r['condition'].split(' in ',1)
            subject=front+' '+r['species']+' in '+region
        # Stable alphabetical order avoids tying the first prompt to a particular gold label.
        parts=sorted([(r['white_part'],'white'),(r['other_part'],r['reference'])])
        for f,(intro,subject_label,part_label) in enumerate(templates):
            for order in ('NP','PN'):
                for j,(part,gold) in enumerate(parts):
                    text=intro
                    intervals={}
                    for k in order:
                        label,value=(subject_label,subject) if k=='N' else (part_label,part)
                        text+=label+':\n'
                        intervals[k]=(len(text),len(text)+len(value))
                        text+=value+'\n'
                    text+='The answer is "'
                    t=tok.encode(text,add_special_tokens=False)
                    spans={k:[j for j,(u,v) in enumerate(t.offsets) if u<b and v>a] for k,(a,b) in intervals.items()}
                    need(tok.decode(t.ids)==text and len(t.ids)<=64 and
                         set(re.findall('[a-z]+',text.lower())).isdisjoint(colours),'prompt')
                    for k,(a,b_) in intervals.items():need(tok.decode([t.ids[j] for j in spans[k]])==text[a:b_],'span')
                    pos=[spans[k][-1] for k in order]+[max(spans['N']+spans['P'])+1,len(t.ids)-1]
                    need(pos==sorted(set(pos)) and max(pos)<64,'visibility')
                    rows.append(dict(case_id=f'b{i}:{f}:{order}:{j}',item=i,noun=r['species'],condition=r['condition'],
                       form=f,order=order,role=j,phrase=part,spans=spans,pos=pos,text=text,ids=t.ids,
                       stage='calibration' if i<8 else 'test',gold=colours.index(gold),reference=r['source']))
    need(len(rows)==len(set(r['text'] for r in rows))==320,'coverage')
    return dict(cases=rows,snapshot=snap,design=panel['design'])

def design():
    q=questions()
    need(file_sha(b.D/'index.json')==ORIG and file_sha(b.D/'selection.json')=='8ded729a4591f4b73728639c428324e34dabab1ba6706fd944890506b002886b','selection hash')
    p=read(b.PLAN)
    scripts={x.name:file_sha(x) for x in [Path(__file__).resolve(),*b.SCRIPTS]}
    p.update(title='P4456 从食物到鸟类部位的同一组单元迁移与上游分解',
       objective='用可查证的部位颜色分离事实准确度和模型行为，检验固定路径能否跨域。',
       hypothesis='固定的 B33 组影响 B34 9998 物种部位分差，关闭后者损伤白色事实多于其他色。',
       principle='外部识别资料，先试跑再开封，候选与干预独立于鸟类答案。',criteria=RULE,
       alternatives='词形、物种熟悉度和部位混杂、并行读出和幅度。',family_ids=['bird-part-colour-cornell-v1'],
       dataset=dict(id='p4456-birds',revision='v1',case_count=320,content_sha256=digest(q),questions_file_sha256=digest(q),
          exposure='Eight pilot, thirty-two held out in this phase. No world truth inferred from the model.',
          split_manifest_sha256=digest([(r['item'],r['stage'],r['case_id']) for r in q['cases']])),
       analysis=dict(method_version='p4456-bird-transfer-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(scripts=scripts,parent=ORIG,refs=file_sha(REF),arms=ARMS,pilot=8),
          required_artifact_roles=['native_field','case_results']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
       environment_sha256=digest(runtime_identity()),inputs_sha256=digest([r['ids'] for r in q['cases']]),questions_file_sha256=digest(q),
       capture=dict(layers=list(range(41)),readouts=['noun','part','newline','answer'],targets=['B34/U9998','B34/U15391'],
       boundary='All B31-34 MLP units at last position. Fixed groups from food discovery; same activation perturbations.',
       batch=8,pad=64,arms=ARMS))
    validate_plan(p)
    return p,q

def check_gate(q,base,stop=True):
    h=color(base['scores'],q)
    g=np.array([r['gold'] for r in q['cases']])
    white=q['design']['colors'].index('white')
    rates=(h>=0).reshape(-1,2,4).mean((0,2))
    w=int(((h==g)&(g==white)).sum())
    o=int(((h==g)&(g!=white)).sum())
    gate=bool(min(rates)>=.55 and (w+o)/len(g)>=.35 and min(w,o)>=4)
    data=dict(hue=rates.tolist(),rows=len(g),white=w,other=o,passed=gate)
    if stop:need(gate,'behaviour gate '+str(data))
    return data

def signed(x,w,ix):
    s=np.where(w[::2],-1,1)
    return ((x[::2]-x[1::2])*s)[ix[::2]]

def scores(q,d,sel):
    cases=q['cases']
    n=len(cases)
    need(n==256 and q==read(d/'questions.json'),'test identity')
    frame=np.array([r['form'] for r in cases])
    gold=np.array([r['gold'] for r in cases])
    cols=q['design']['colors']
    white=cols.index('white')
    w=gold==white
    need(np.all(w.reshape(-1,2).sum(1)==1),'pair')
    hist=baseline(d,n)
    with np.load(prev.D/'weights.npz') as f:
        axis=f['scale']*f['w']*f['gamma']
        a33=f['a33']
        n34=f['n34']
    parts={'through30':hist[:,31]}
    for level in [31,32,33,34]:
        with np.load(d/f'natural_b{level}.npz') as v:
            cap.verify({k:v[k] for k in v.files})
            post=f64(v['post'][0])@axis
            parts['att'+str(level)]=post-hist[:,level]
            if level<34:
                new=f64(v['output'][0])@axis
                if level<33:need(np.max(abs(new-hist[:,level+1]))<1e-8,'history')
                else:
                    hist=np.column_stack((hist,new))
                    raw=v['product'][0]
                parts['mlp'+str(level)]=new-post
            else:
                natural=f64(v['up'][0,:,9998])
                z=f64(v['product'][0])
                rel=float(np.linalg.norm(z[:,15391])*n34[15391]/(np.linalg.norm(z[:,9998])*n34[9998]))
    parts['scale_round']=natural-sum(parts.values())
    with np.load(d/'controls.npz') as f:
        weights=np.zeros((17408,5120),np.float32)
        weights[f['ids']]=f['columns']
        x,doses=b.scaled(raw,weights,sel['indices'])
        need(all(np.array_equal(v,f['override_'+k]) for k,v in x.items()),'equal controls')
    ratio=[doses[k]/doses['positive'] for k in ('equal0','equal1')]
    fit=bool(np.min(ratio)>=.98 and np.max(ratio)<=1.02)
    pos=sel['indices']['positive']
    estimate=f64(raw[:,pos])@a33[pos]
    h,m,u,g,top={},{},{},{},{}
    ids=sum(q['design']['choices'],[])
    for k in ARMS:
        with np.load(d/(k+'.npz')) as f:
            r=f['raw'].astype(float)
            s=f['scores']
            if k=='base':
                gate=check_gate(q,dict(scores=s),False)
                ref={l:f[l] for l in f.files}
            if k=='sham':need(all(np.array_equal(v,f[l]) for l,v in ref.items()),'sham')
            if k=='off':need(not f['product'].any(),'off')
            else:need(np.array_equal(cap.to_bits(cap.as_float(f['gate'])*cap.as_float(f['up'])),f['product']),'product')
            for j,bundle in enumerate(q['design']['choices']):
                scores=np.logaddexp.reduce(r[:,[ids.index(t) for t in bundle]],axis=1)
                need(np.max(abs(scores-s[:,j]))<1e-5,'pool')
            need(np.all(s[:,13]>=r.max(1)) and np.all(s[:,13]>=s[:,14]),'top')
            for i,t in enumerate(s[:,11]):
                if t in ids:need(s[i,13]==r[i,ids.index(t)],'token')
            h[k]=color(s,q)
            m[k]=margin(r,q)
            u[k]=f64(f['up'])
            g[k]=f64(f['gate'])
            top[k]=np.where(s[:,13]>s[:,14],s[:,11],-1).astype(int)
    need(np.array_equal(u['base'],natural) and np.array_equal(u['restore'],natural)
         and np.array_equal(u['only'],u['positive']) and np.array_equal(g['restore'],g['positive'])
         and np.array_equal(g['only'],g['base']),'branch')
    outcome=dict(gate=gate,energy15391=rel,dose=[float(np.min(ratio)),float(np.max(ratio))],
                 calibrated=fit,frames={},scope=RULE)
    bh=h['base']
    boot=np.random.default_rng(4456).multinomial(32,[1/32]*32,size=4000)
    for frame_id in (-1,0,1):
        ix=frame==frame_id if frame_id!=-1 else np.ones(n,bool)
        y=signed(natural,w,ix)
        def fraction(v):return float(y@signed(v,w,ix)/(y@y)) if y@y>0 else 0.
        stats={}
        for k in ARMS:
            got=h[k]==gold
            changed=(h[k]!=bh)
            ok=(bh==gold)
            report=dict(hits=int((got&ix).sum()),lost=int((ok&~got&ix).sum()),gains=int((~ok&got&ix).sum()),
                    hue=int(((h[k]>=0)&ix).sum()),ties=int(((top[k]<0)&ix).sum()),
                    share=fraction(natural-u[k]),rms_M=rms((m[k]-m['base'])[ix]))
            for label,sub in [('white',w),('other',~w),('modelWhite',bh==white),('modelOther',(bh>=0)&(bh!=white))]:
                eligible=ix&sub&(ok if label in ('white','other') else True)
                lost=eligible&changed
                count=eligible.reshape(-1,8).sum(1)
                per=lost.reshape(-1,8).sum(1)/np.maximum(count,1)
                d=dict(rows=int(eligible.sum()),species=int(sum(count>0)),lost=int(lost.sum()),
                       flips=int((lost&(h[k]>=0)).sum()),tie=int((lost&(top[k]<0)).sum()),
                       noncolour=int((lost&(h[k]<0)&(top[k]>=0)).sum()),
                       rate=float(per[count>0].mean()) if count.any() else None)
                report[label]=d
                if k=='off' and label in ['white','other']:
                    den=boot@(count>0)
                    values=np.divide(boot@per,den,out=np.full(len(den),np.nan),where=den>0)
                    if label=='white':white_boot=values
                    else:delta=white_boot-values
            report['diff']=report['white']['rate']-report['other']['rate'] if min(report[a]['species'] for a in ['white','other']) else None
            stats[k]=report
        ok=stats['positive']
        shift=ok['rms_M']
        ue=rms((m['only']-m['positive'])[ix])
        re=rms((m['restore']-m['base'])[ix])
        ctrl=max(abs(stats[a]['share']) for a in ['equal0','equal1'])
        dist=delta[np.isfinite(delta)]
        outcome['frames'][str(frame_id)]=dict(arms=stats,components={k:fraction(v) for k,v in parts.items()},
            interval=np.quantile(dist,[.025,.975]).tolist() if len(dist) else None,d_mean=float(y.mean()),d_rms=rms(y),
            shift_prediction=fraction(estimate),up_rmse=rms((natural-u['positive']-estimate)[ix]),
            up_null=rms((natural-u['positive'])[ix]),max_control=ctrl,rescue=re,only_error=ue,
            group=gate['passed'] and fit and ok['share']>=.15 and ok['share']>ctrl+.05,
            mediated=gate['passed'] and shift>=.25 and max(ue,re)<=.5*shift)
    frames=outcome['frames']
    off=frames['-1']['arms']['off']
    alt=frames['-1']['arms']['off15391']
    outcome['white_effect']=bool(gate['passed'] and min(off[k]['species'] for k in ['white','other'])>=12 and
        off['diff']>=.20 and frames['-1']['interval'][0]>0 and all((frames[k]['arms']['off']['diff'] or 0)>0 for k in ['0','1']))
    outcome['selective']=outcome['white_effect'] and .8<=rel<=1.25 and off['white']['rate']>=alt['white']['rate']+.1
    for tag in ['group','mediated']:outcome[tag]=all(frames[k][tag] for k in ['0','1'])
    table=[]
    for i,r in enumerate(cases):
        row={k:r[k] for k in ['case_id','noun','condition','phrase','form','order','reference']}
        row.update(gold=cols[gold[i]],z9998=z[i,9998],projected_loss=estimate[i],**{k:v[i] for k,v in parts.items()})
        for k in ARMS:
            j=h[k][i]
            row[k+'_answer']=cols[j] if j>=0 else 'tie' if top[k][i]<0 else 'noncolour'
            row[k+'_M']=m[k][i]
            row[k+'_u']=u[k][i]
        table.append(row)
    return outcome,table,[]

def inventory():
    return {p.relative_to(D).as_posix():file_sha(p) for p in D.rglob('*') if p.is_file() and p!=D/'index.json'}

def main(args):
    check_write(ROOT,6*2**30)
    pl,q=design()
    if args.action=='check':return host.preflight(pl,ROOT,args.token_file)
    host.reviewed(pl,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(src.inventory(b.D)==read(b.D/'index.json')['files'],'food inventory')
    sel=read(b.D/'selection.json')
    pilot=dict(q,cases=q['cases'][:64])
    test=dict(q,cases=q['cases'][64:])
    if args.action=='local':
        import gc
        with GpuLease():
            D.mkdir()
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'selected.json',sel)
                for split,batch,arms in [('pilot',pilot,ARMS[:2]),('test',test,ARMS)]:
                    path=D/split
                    path.mkdir()
                    host.engine.run(batch,path,sel,arms,path,PLAN,PF,RULE,fresh=True,
                                    gate=check_gate if split=='pilot' else None)
                    gc.collect()
                    import torch
                    torch.cuda.empty_cache()
                    if split=='pilot':
                        with np.load(path/'base.npz') as data:save(path/'gate.json',check_gate(pilot,data))
                host.write(D,*scores(test,D/'test',sel),first=True)
                need(design()[0]==pl,'plan drift')
                idx['state']='completed'
            except BaseException as e:
                idx['error']=traceback.format_exc()
                if isinstance(e,(TimeoutError,KeyboardInterrupt)):idx['state']='interrupted'
                raise
            finally:
                idx.update(end=parent.now(),files=inventory())
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['files']==inventory() and idx['state']=='completed' and read(D/'selected.json')==sel,'identity')
    with np.load(D/'pilot/base.npz') as data:
        need(read(D/'pilot/questions.json')==pilot and check_gate(pilot,data)==read(D/'pilot/gate.json'),'pilot')
    host.write(D,*scores(test,D/'test',sel),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
