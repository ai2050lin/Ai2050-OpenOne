"""Replay the archived last-block edits with the original BF16 projection shape."""
import numpy as np
from b39_colour_continuation import R,FILES,read,rows
from real_object_color_atlas import logits_info,rotate

def load_arms():
    w=R/FILES['overlap'][0]
    controls={r['case_id']:r['control_units'] for r in rows(w/'case_results.jsonl') if r.get('stage')=='historical'}
    groups=read(w/'protocol.json')['analysis']['selection']['ids']
    return controls,groups,read(R/FILES['native'][0]/'frozen-candidates.json')

def replay(m,l,qq,active,post,y,choices,control,groups,nominations):
    t=m.t
    group=groups|{c+'_full':groups['shared']+groups[c+'_only'] for c in ('gray','green')}
    opposite={'green':'gray','gray':'green'}
    ids=lambda xs:t.tensor(xs,device='cuda',dtype=t.long)
    batch=t.arange(12,device='cuda')[:,None]
    raw=t.zeros((12,64,active.shape[-1]),dtype=t.bfloat16,device='cuda')
    raw[:,-1]=active
    ref=m.logits(y)
    unit=lambda name:[group[name]]*12
    def ctrl(name):
        return [control[q['parents']['overlap']][name] for q in qq]
    def proj(sets,gamma=1.,restore=False):
        b=raw.clone();ind=ids(sets);before=b[batch,-1,ind].clone()
        b[batch,-1,ind]=(before.float()*(1-gamma)).to(b.dtype)
        if restore:b[batch,-1,ind]=before
        return post+l.mlp.down_proj(b)[:,-1]
    def delta(v):return v.float()-y.float()
    def rotate_y(v):return (y.float()+rotate(delta(v))).to(y.dtype)
    def mag(v):return delta(v).norm(dim=-1)
    def scaled(v,amount):return (y.float()+delta(v)*(amount/mag(v).clamp_min(1e-12))[:,None]).to(y.dtype)
    restored=proj([sorted(set(sum(groups.values(),[])))]*12,restore=True)
    recovered=(m.logits(restored)==ref).all(-1)&(restored==y).all(-1)
    out=[{} for _ in qq]
    def check(key,st,doses=None):
        logits=m.logits(st)
        top=logits.argmax(-1);vals=logits_info(logits,choices).cpu().numpy()
        winners=logits.gather(1,top[:,None])[:,0].float();runner=logits.clone();runner.scatter_(1,top[:,None],float('-inf'))
        seconds=runner.argmax(-1);max2=runner.gather(1,seconds[:,None])[:,0].float()
        for i,q in enumerate(qq):
            old=q['arms'][key]
            er=float(np.abs(vals[i]-np.array(old['scores'])).max())
            dose=float(doses[i]) if doses is not None else None
            name=key.split('/',1)[1];reg=key.split('/')[0]
            if dose is None:want=None
            elif reg=='native':want=old['doses'][0 if name=='unit' else 1]
            elif reg=='dose':want=old['doses']['actual']
            else:want=old['doses'][name.partition('/')[2] or 'edit']
            valid=bool(recovered[i]) and int(top[i])==old['id'] and er<=1e-5 and (want is None or abs(want-dose)<=1e-4)
            out[i][key]=dict(top=int(top[i]),logit=float(winners[i]),runner=int(seconds[i]),runner_logit=float(max2[i]),score_error=er,dose=dose,archived_dose=want,verified=valid)
    edits={n:proj(unit(n)) for n in group}
    for reg in ('native','dose','overlap'):
        check(reg+'/native',y);check(reg+'/physical',restored)
    for n,v in edits.items():
        check('overlap/'+n,v,mag(v))
        vr=rotate_y(v);check('overlap/'+n+'/rotate',vr,mag(vr))
        vc=scaled(proj(ctrl(n)),mag(v));check('overlap/'+n+'/control',vc,mag(vc))
        if n.endswith('_only'):
            op=scaled(edits[opposite[n.split('_')[0]]+'_only'],mag(v))
            check('overlap/'+n+'/opposite',op,mag(op))
    own=proj([group[q['expected']+'_full'] for q in qq])
    decoy=scaled(proj([nominations[q['expected']]['decoy_units'] for q in qq]),mag(own))
    for n,v in [('unit',own),('unit_ctrl',rotate_y(own)),('decoy',decoy)]:check('native/'+n,v,mag(v))
    for n in groups:
        for suffix in ('','/control'):
            name=n+suffix;key='dose/'+name
            gamma=t.tensor([q['arms'][key]['doses']['gamma'] for q in qq],device='cuda')[:,None]
            v=proj(ctrl(n) if suffix else unit(n),gamma)
            check(key,v,mag(v))
            if not suffix:
                vr=rotate_y(v);check(key+'/rotate',vr,mag(vr))
    return out
