"""Native query substitution and source-resolved writes at the last readout."""
import time
import numpy as np
from fruit_competition_protocol import I
from real_object_color_material import COLORS

COMMON=('own','rival','both','full','delete')
CONTROL=('own','rival','full','delete')
ARMS=('native','own','rival','rest','both','full','delete',*('same_'+k for k in COMMON),'same_rest',*('rot_'+k for k in CONTROL),'restore')
DOSED=tuple('same_'+k for k in COMMON)+tuple('rot_'+k for k in CONTROL)

def norm(tensor):
    return tensor.float().norm(dim=-1)

def bf(tensor):
    import torch
    return tensor.detach().contiguous().cpu().view(torch.uint16).numpy()

def split_sources(m,layer,c,q,k,v,z):
    t=m.t
    h=21
    rows=c['rows'];valid=c['valid'];width=valid.shape[-1]
    for j,item in enumerate(rows):
        partner=rows[j^1]
        assert all(item[key]==partner[key] for key in ('family_id','order','frame','arm')) and item['member']!=partner['member']
    ix=t.tensor([1,0,3,2,5,4,7,6],device=q.device)
    prob=m.read(q[:,:,-1:],k,valid[:,None,None,:])[:,h]
    alt=m.read(q[ix,:,-1:],k,valid[:,None,None,:])[:,h]
    vv=v[:,h//m.groups].float()
    tokens=t.arange(width,device=q.device)
    def line(side):
        first=c['region'][:,1,side].int().argmax(-1)
        last=c['region'][:,2,side].int().argmax(-1)
        return (tokens>=first[:,None])&(tokens<=last[:,None])
    own=line(0);rival=line(1);rest=valid&~(own|rival)
    assert not (own&rival).any() and ((own|rival|rest)==valid).all()
    weight=layer.self_attn.o_proj.weight[:,h*128:(h+1)*128].float()
    diff=alt-prob
    def weighted(att):return t.einsum('bt,btd->bd',att,vv)
    directions={key:weighted(diff*mask) for key,mask in [('own',own),('rival',rival),('rest',rest)]}
    directions.update(full=weighted(diff),delete=-weighted(prob*c['region'][:,0,0]))
    directions['both']=directions['own']+directions['rival']
    native=z[:,-1,h*128:(h+1)*128].float()
    def length(vector):return norm(vector@weight.T)
    dose=t.stack([length(directions[key]) for key in COMMON]).amin(0)
    rest_ok=dose<=2*length(directions['rest'])
    for key in (*COMMON,'rest'):
        vec=directions[key];scale=dose/length(vec).clamp_min(1.e-12)
        if key=='rest':scale=scale*rest_ok
        directions['same_'+key]=vec*scale[:,None]
    for key in CONTROL:
        rot=directions[key].roll(37,-1).clone();rot[:,::2]*=-1
        directions['rot_'+key]=rot*(dose/length(rot).clamp_min(1.e-12))[:,None]
    details=dict(q0=bf(q[:,h,-1]),q1=bf(q[ix,h,-1]),k=bf(k[:,h//m.groups]),v=bf(v[:,h//m.groups]),
        p0=prob.cpu().numpy(),p1=alt.cpu().numpy(),zone=t.stack((own,rival,rest),1).cpu().numpy(),native_head=bf(z[:,-1,h*128:(h+1)*128]),
        target=dose.cpu().numpy(),rest_ok=rest_ok.cpu().numpy(),sum_error=(norm(directions['both']+directions['rest']-directions['full'])/norm(directions['full']).clamp_min(1e-12)).cpu().numpy(),
        native_error=(norm(native-weighted(prob))/norm(native).clamp_min(1e-12)).cpu().numpy())
    for key in ('own','rival','rest','full','delete'):
        details[key]=directions[key].cpu().numpy()
        details[key+'_write']=(directions[key]@weight.T).cpu().numpy()
    return directions,details,bf(weight.to(z.dtype))

def capture(m,qs,width,s,w,label):
    t=m.t;chunks=I.D.batches(m,qs,width);start=time.monotonic()
    tri=t.ones(width,width,dtype=t.bool,device='cuda').tril()
    for c in chunks:
        c.update(states={'native':c.pop('x')},doses={},detail={},exact=t.ones(8,device='cuda',dtype=t.bool))
    for b in range(40):
        with m.block(b) as layer:
            for c in chunks:
                valid=c['valid'];mask=tri&valid[:,None,None,:]
                pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                next_states={};ends={}
                for arm in ARMS if b>=28 else ('native',):
                    if b!=28 or arm=='native':
                        x=c['states']['native' if b==28 else arm].cuda()
                        q,k,v=m.qkv(layer,x,m.rope(x,pos))
                        z=m.attention(layer,q,k,v,mask).reshape_as(x)
                    zz=z
                    if b==28:
                        sl=slice(21*128,22*128)
                        if arm=='native':
                            directions,c['detail'],weight=split_sources(m,layer,c,q,k,v,z)
                            if not (w/'B28-H21-WO.npy').exists():np.save(w/'B28-H21-WO.npy',weight)
                        else:
                            zz=z.clone();orig=z[:,-1,sl]
                            zz[:,-1,sl]=(orig.float()+directions['full' if arm=='restore' else arm]).to(orig.dtype)
                            if arm=='restore':zz[:,-1,sl]=orig
                    post=x+layer.self_attn.o_proj(zz)
                    if b==28:
                        if arm=='native':basepost=post[:,-1].float().clone()
                        c['doses'][arm]=norm(post[:,-1].float()-basepost).tolist()
                    hidden=layer.post_attention_layernorm(post)
                    g=layer.mlp.gate_proj(hidden);u=layer.mlp.up_proj(hidden);a=layer.mlp.act_fn(g)*u
                    y=post+layer.mlp.down_proj(a)
                    if arm=='native':base=y
                    elif arm=='restore':c['exact'] &= (y==base).flatten(1).all(-1)
                    if b<39:next_states[arm]=y.cpu()
                    else:
                        ends[arm]=y[:,-1].clone()
                        if arm in ('native','full'):
                            units=s['candidate']['units']
                            for key,value in [('G',g[:,-1,units]),('U',u[:,-1,units]),('A',a[:,-1]),('post',post[:,-1]),('end',y[:,-1])]:
                                c['detail'][arm+'_'+key]=bf(value)
                c['states']=next_states
                if b==39:
                    c['scores']={};c['tops']={};c['kl']={}
                    for arm,end in ends.items():
                        logits=m.logits(end)
                        if arm=='native':base_logits=logits;base_lp=logits.float().log_softmax(-1)
                        if arm=='restore':c['exact'] &= (logits==base_logits).all(-1)
                        c['scores'][arm]=I.Q.B.logits_info(logits,s['choices']).tolist()
                        c['tops'][arm]=logits.argmax(-1).tolist()
                        c['kl'][arm]=(base_lp.exp()*(base_lp-logits.float().log_softmax(-1))).sum(-1).tolist()
        if b%4==3 or b==0:I.progress('B28 three-source writes '+label,b+1,40,start,m)
    details={key:np.concatenate([c['detail'][key] for c in chunks]) for key in chunks[0]['detail']}
    name='components-'+label+'.npz'
    np.savez_compressed(w/name,ids=[q['case_id'] for q in qs],**details)
    output=[]
    for c in chunks:
        for j,q in enumerate(c['rows']):
            scores={key:values[j] for key,values in c['scores'].items()}
            d=c['detail'];target=float(d['target'][j])
            doses={k:v[j] for k,v in c['doses'].items()}
            row=dict(case_id=q['case_id'],family=q['family_id'],trial=q['trial'],frame=q['frame'],equal=bool(c['exact'][j]),target=target,doses=doses,
                margins={k:values[COLORS.index(q['own'])]-values[COLORS.index(q['other'])] for k,values in scores.items()},scores=scores,
                tops={k:v[j] for k,v in c['tops'].items()},kl={k:v[j] for k,v in c['kl'].items()},raw_file=name,
                rest_measurable=bool(d['rest_ok'][j]),sum_error=float(d['sum_error'][j]),native_error=float(d['native_error'][j]))
            if not row['rest_measurable']:
                for key in ('doses','margins','scores','tops','kl'):row[key]['same_rest']=None
                row['missing_rest']='Equalizing the remaining prefix requires more than twofold amplification.'
            row['dose_ok']=bool(target>=.01 and all(.9<=doses[key]/target<=1.1 for key in DOSED))
            output.append(row)
    return output,name

def restore_b39(m,w,name,s,edits,width):
    t=m.t;uix=s['candidate']['units'];by={r['case_id']:r for r in edits}
    with np.load(w/name,allow_pickle=False) as archive,m.block(39) as layer:
        ids=archive['ids'].tolist()
        arrays={k:t.from_numpy(archive[k]).view(t.bfloat16) for branch in ('native','full') for k in [branch+'_'+n for n in ('G','U','A','post','end')]}
        for off in range(0,len(ids),8):
            def arr(key):return arrays[key][off:off+8].cuda()
            a0=arr('native_A');aq=arr('full_A');p0=arr('native_post');pq=arr('full_post')
            y0=arr('native_end');yq=arr('full_end')
            temp=t.zeros(8,width,aq.shape[-1],device='cuda',dtype=aq.dtype)
            def write(a):
                temp[:,-1]=a
                return layer.mlp.down_proj(temp)[:,-1]
            d0=write(a0);dq=write(aq)
            arms={'restore':p0+d0,'query_replay':pq+dq,'bypass':p0+dq,'all_mlp':pq+d0}
            same=(arms['restore']==y0).all(-1)&(arms['query_replay']==yq).all(-1)
            for key,groups in [('G',layer.mlp.act_fn(arr('native_G'))*arr('full_U')),('U',layer.mlp.act_fn(arr('full_G'))*arr('native_U')),('GU',a0[:,uix])]:
                a=aq.clone();a[:,uix]=groups;arms[key]=pq+write(a)
            remaining=a0.clone();remaining[:,uix]=aq[:,uix];arms['remaining']=pq+write(remaining)
            for key in ('GU','bypass','remaining'):
                delta=arms[key].float()-yq.float();arms[key+'_rot']=(yq.float()+I.Q.B.rotate(delta)).to(yq.dtype)
            for j,key in enumerate(ids[off:off+8]):by[key]['B39']=dict(exact=bool(same[j]),arms={})
            for label,value in arms.items():
                logits=m.logits(value);scores=I.Q.B.logits_info(logits,s['choices']).tolist();tops=logits.argmax(-1).tolist();dose=norm(value.float()-yq.float()).tolist()
                for j,key in enumerate(ids[off:off+8]):
                    by[key]['B39']['arms'][label]=dict(scores=scores[j],top=tops[j],dose=dose[j])
