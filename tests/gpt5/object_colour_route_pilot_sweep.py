"""Layer-streamed 8x80 intervention sweeps using Qwen's native SDPA and BF16 addition."""
from collections import defaultdict
import time

import numpy as np

from object_colour_route_pilot import BATCH, WIDTH


BASE, EARLY, EARLY_ROT, LATE, LATE_ROT, BOTH, BOTH_ROT = ('native','early','early_rot','late','late_rot','both','both_rot')
CAL = (BASE, EARLY)
SCI = (BASE, EARLY, EARLY_ROT, LATE, LATE_ROT, BOTH, BOTH_ROT)


def bf_bits(t, x):
    return x.detach().contiguous().view(t.uint16).cpu().numpy().copy()


def fp(x):
    return x.detach().float().cpu().numpy().copy()


def dose_ok(t, actual, sham):
    target = actual.float().norm(dim=-1)
    given = sham.float().norm(dim=-1)
    return (given-target).abs() <= t.where(target >= .01, .1 * target, .01), target, given


def rotate_at(t, origin, delta):
    direction = delta.roll(173, dims=-1).clone()
    direction[..., ::2] *= -1
    target = delta.norm(dim=-1)
    scale = t.ones_like(target)
    best, err = origin, target
    for _ in range(3):
        value = (origin.float() + direction * scale[..., None]).to(origin.dtype)
        delivered = (value.float() - origin.float()).norm(dim=-1)
        distance = (delivered - target).abs()
        improve = distance < err
        best = t.where(improve[..., None], value, best)
        err = t.minimum(err, distance)
        scale *= t.where(delivered > 0, target / delivered.clamp_min(1e-20), t.ones_like(target))
    return best


def make_packs(m, originals, wanted, history, idx_step, arms, sentinel=False):
    t = m.t
    by_case = {q['case_id']: q for q in originals}
    live = []
    for q in originals:
        case = q['case_id']
        if sentinel or idx_step == 0:
            active = idx_step < len(history[BASE][case]) if sentinel else True
        else:
            active = case in wanted or len(history[BASE][case]) > idx_step
        if active:
            live.append(case)
    triangle = t.ones(WIDTH, WIDTH, dtype=t.bool, device='cuda').tril()
    cols = t.arange(WIDTH,device='cuda')
    packs = []
    for start in range(0,len(live),BATCH):
        group = live[start:start+BATCH]
        qslots = [(j,wanted[c]) for j,c in enumerate(group) if c in wanted]
        if not qslots:
            continue
        group += [group[-1]] * (BATCH-len(group))
        variables = {}
        for arm in arms:
            seq = [by_case[c]['input_ids'] + history[arm][c][:idx_step] for c in group]
            left = [WIDTH-len(s) for s in seq]
            assert min(left)>=0
            ids = t.tensor([[m.tok.pad_token_id] * offset + s for s,offset in zip(seq,left)],device='cuda')
            visible = cols[None] >= t.tensor(left,device='cuda')[:,None]
            mask = visible[:,None,None,:] & triangle
            pos = (visible.cumsum(-1)-1).masked_fill(~visible,0)
            focus = t.zeros((BATCH,WIDTH),dtype=t.bool,device='cuda')
            source = t.zeros_like(focus)
            for lane,q in qslots:
                source[lane,[left[lane]+i for i in q['span']]] = True
                focus[lane,left[lane]+q['request_position']:] = True
            variables[arm]=dict(x=m.decoder.embed_tokens(ids).cpu(), mask=mask, pos=pos, focus=focus,
                source=source,left=left, visible=visible, ids=ids)
        packs.append(dict(slots=qslots, states=variables))
    return packs


def write_with_late(m, layer, work, x, q, k, v, native_context, post):
    t=m.t
    source = work['source'][:,None,:,None]
    edited_v = v.masked_fill(source,0)
    assert t.equal(t.where(source, v, edited_v), v) and not bool(edited_v.masked_select(source).any())
    edited = m.attention(layer,q,k,edited_v,work['mask']).reshape_as(x)
    active = work['focus'][...,None]
    context = t.where(active,edited,native_context)
    blocked = x + layer.self_attn.o_proj(context)
    restored = x + layer.self_attn.o_proj(t.where(active,native_context,context))
    return blocked, restored


def capture_raw(m, pack, work, q, k, v, samples, arm, post, blocked, sham):
    for lane,row in pack['slots']:
        at = [work['left'][lane]+j for j in row['span']]
        source = samples[row['case_id']][arm]
        heads = m.read(q[lane:lane+1,:,-1:], k[lane:lane+1], work['mask'][lane:lane+1,:,-1])
        source['attention'].append(fp(heads[0,:,at]))
        source['q'].append(bf_bits(m.t,q[lane,:,-1]))
        source['k'].append(bf_bits(m.t,k[lane,:,at]))
        source['v'].append(bf_bits(m.t,v[lane,:,at]))
        source['endpoints'].append(bf_bits(m.t,m.t.stack([post[lane,-1],blocked[lane,-1],sham[lane,-1]])))


def sweep(m, originals, wanted, histories, step, arms, donors, native_fields, *, calibration=False, sentinel=False):
    from long_color_binding import progress

    t = m.t
    packs = make_packs(m,originals,wanted,histories,step,arms,sentinel=sentinel)
    traces = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    checks = defaultdict(lambda:defaultdict(list))
    started = time.monotonic()
    for index in range(40):
        with m.block(index) as layer:
            for pack in packs:
                layer_deltas, states = {}, {}
                for arm in arms:
                    cfg=pack['states'][arm]
                    x=cfg['x'].cuda()
                    q,k,v=m.qkv(layer,x,m.rope(x,cfg['pos']))
                    context=m.attention(layer,q,k,v,cfg['mask']).reshape_as(x)
                    post=x+layer.self_attn.o_proj(context)
                    if calibration or arm in (LATE,BOTH):
                        blocked,restore=write_with_late(m,layer,cfg,x,q,k,v,context,post)
                        delta=blocked.float()-post.float()
                        sham=rotate_at(t,post,delta)
                        ok,actual,matched=dose_ok(t,delta,sham.float()-post.float())
                        for lane,row in pack['slots']:
                            cid=row['case_id']
                            qstart=cfg['left'][lane]+row['request_position']
                            traces[cid][arm]['dose'].append(fp(t.stack([actual[lane,qstart:],matched[lane,qstart:]])))
                            checks[cid][arm].append(bool(ok[lane,qstart:].all()) and t.equal(restore[lane],post[lane]) and t.equal(blocked[lane,:qstart],post[lane,:qstart]))
                        if step==0 and calibration:
                            capture_raw(m,pack,cfg,q,k,v,traces,arm,post,blocked,sham)
                        if not calibration:
                            layer_deltas[arm]=delta
                            post=blocked
                    elif arm in (LATE_ROT,BOTH_ROT):
                        paired = {LATE_ROT:LATE,BOTH_ROT:BOTH}[arm]
                        delta = layer_deltas[paired]
                        sham = rotate_at(t,post,delta)
                        ok,actual,matched = dose_ok(t,delta,sham.float()-post.float())
                        for lane,row in pack['slots']:
                            cid=row['case_id']; qstart=cfg['left'][lane]+row['request_position']
                            traces[cid][arm]['dose'].append(fp(t.stack([actual[lane,qstart:],matched[lane,qstart:]])))
                            checks[cid][arm].append(bool(ok[lane,qstart:].all()) and t.equal(sham[lane,:qstart],post[lane,:qstart]))
                        post=sham
                    write=layer.mlp(layer.post_attention_layernorm(post))
                    y=post+write
                    if index==20 and not sentinel:
                        y=y.clone()
                        for lane,row in pack['slots']:
                            cid=row['case_id']; site=cfg['left'][lane]+row['span'][-1]
                            p,w,n=(a[lane,site] for a in (post,write,y))
                            donor=donors[cid]
                            replacement=p+donor
                            delta=(replacement.float()-n.float())[None]
                            sham=rotate_at(t,n[None],delta)[0]
                            ok,actual,matched=dose_ok(t,delta,(sham.float()-n.float())[None])
                            if arm==BASE:
                                native=bf_bits(t,t.stack((p,w,n)))
                                checks[cid]['early_native'].append(np.array_equal(native_fields[cid],native) if step==0 else True)
                                checks[cid]['early_restore'].append(t.equal(p+w,n))
                                traces[cid][BASE]['early_dose'].append([float(actual[0]),float(matched[0])])
                                traces[cid][BASE]['early_fields'].append(bf_bits(t,t.stack((p,w,n,donor,replacement,sham))))
                                checks[cid]['early_dose'].append(bool(ok[0]) and float(actual[0])>0.)
                            if arm in (EARLY, BOTH, BOTH_ROT):
                                y[lane,site]=replacement
                            elif arm==EARLY_ROT:
                                y[lane,site]=sham
                    if not calibration and not sentinel:
                        ref = {LATE:BASE, LATE_ROT:BASE, BOTH:EARLY, BOTH_ROT:EARLY}.get(arm)
                        if ref:
                            u=pack['states'][ref]
                            for lane,row in pack['slots']:
                                cid=row['case_id']; start=cfg['left'][lane]+row['request_position']; start_ref=u['left'][lane]+row['request_position']
                                a=cfg['left'][lane]; b=u['left'][lane]
                                checks[cid][arm].append(t.equal(y[lane,a:start],states[ref][lane,b:start_ref]))
                    if not calibration and index==39 and not sentinel:
                        for lane,row in pack['slots']:
                            traces[row['case_id']][arm]['b39_final'].append(bf_bits(t,y[lane,-1]))
                    states[arm]=y if index<39 else y[:,-1].contiguous()
                    cfg['x']=states[arm].cpu()
        if index in (0,9,19,29,39):
            progress(f'route {"calibration" if calibration else "sentinel" if sentinel else "factorial"} step {step+1}', index+1, 40, started, m)
    out=defaultdict(dict)
    for pack in packs:
        for arm in arms:
            vocab=bf_bits(t,m.logits(pack['states'][arm]['x'].cuda()))
            for lane,row in pack['slots']:
                out[row['case_id']][arm]=vocab[lane]
    return out, checks, traces
