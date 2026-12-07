# -*- coding: utf-8 -*-
# Patch 2: run_packet intervention logic, analyse criteria, decide, selftest for C4.
p='tests/gpt5/unaided_colour_c4_donor_source.py'
s=open(p,encoding='utf-8').read()

# ---- run_packet: replace the per-arm inner block and base-arm machinery ----
old_block=s[s.index('    arm_list=arm_specs();names=[a[\'name\'] for a in arm_list]'):s.index('    lg={}\n    for arm,br in zip(arm_list,states):')]
new_block='''    arm_list=arm_specs();names=[a['name'] for a in arm_list]
    c['ang']=model.rope(c['x'].cuda(),c['position'])
    ang=c['ang'];mask=c['mask'];x0=c['x'].cuda()
    states=[x0 for _ in arm_list]
    mechs={a['name']:np.zeros((n,mlen),np.float16) for a in arm_list}
    head0=None
    # per-arm layer-0 source masks (only for mode='mask' arms)
    masks={}
    for arm in arm_list:
        if arm['mode']=='mask':
            sp=spans[arm['tgt']]
            base_m=mask[:,0]
            kallow=sp[:,None,:] if arm['kind']=='self' else (~sp)[:,None,:]
            m=t.where(sp[:,:,None],base_m&kallow,base_m)
            masks[arm['name']]=m[:,None]
    for b in range(LAYERS):
        with model.block(b) as layer:
            for ai,arm in enumerate(arm_list):
                m=arm['mode']
                cut_here=m=='cut' and b in arm['layers']
                arm_mask=masks.get(arm['name']) if b==0 else None
                sp=spans[arm['tgt']] if (cut_here or m=='headcut') else None
                x=states[ai]
                q,k,v=model.qkv(layer,x,ang)
                z=model.attention(layer,q,k,v,masks[arm['name']] if b==0 and arm['mode']=='mask' else mask).reshape_as(x)
                if m=='headcut' and b==0:
                    keep=t.ones(NH,1,device='cuda',dtype=z.dtype);keep[arm['head']]=0
                    z2=(z.view(z.shape[0],z.shape[1],NH,128)*keep).view_as(z)
                    z=t.where(sp[:,:,None],z2,z)
                att=layer.self_attn.o_proj(z)
                if cut_here and arm['chan']=='att':
                    att=att.masked_fill(sp[:,:,None],0.)
                p=x+att
                h=layer.post_attention_layernorm(p)
                a=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                if cut_here and arm['chan']=='mlp':
                    a=a.masked_fill(sp[:,:,None],0.)
                x=p+layer.mlp.down_proj(a)
                states[ai]=x
                nm=arm['name']
                if b==34:
                    mechs[nm][:,:len(U)]=a[:n,-1,U].float().cpu().numpy().astype(np.float16)
                if b in head_cols:
                    o,hid=head_cols[b]
                    mechs[nm][:,o:o+128*len(hid)]=z[:n,-1].view(n,40,128)[:,hid,:].reshape(n,-1).float().cpu().numpy().astype(np.float16)
                if b==0 and nm=='base':
                    zn=z[:n].view(n,z.shape[1],NH,128).norm(dim=-1).float().cpu().numpy().astype(np.float32)
                    spn=spans['noun'][:n].float().cpu().numpy()[:,:,None]
                    cnt=np.maximum(spn.sum(1),1)
                    head0_noun=(zn*spn).sum(1)/cnt
                    head0=zn[:,-1]
        if b==0 or b%10==9:
            progress(f'packet {index+1}/{total} ({packet["split"]}, {n} rows)',index*LAYERS+b+1,total*LAYERS,start,model)
    assert head0 is not None
'''
s=s.replace(old_block,new_block)

# family gate + head0 in info
s=s.replace("""        family_max_abs=dict(mlp=float((lg['mlp-cutall'].float()-lg['mlp-res@0'].float()).abs().max()),
                            att=float((lg['att-cutall'].float()-lg['att-res@0'].float()).abs().max()),
                            emb=float((lg['emb-noun'].float()-bf).abs().max())))""",
"""        family_max_abs=dict(mask=float((lg['att0-self'].float()-lg['att0-none'].float()).abs().max()),
                            head=float((lg['att0-h0'].float()-bf).abs().max())))""")

# return dict: add head0 arrays
s=s.replace("""    return dict(info=info,names=names,scores=S.astype(np.float32),top=TOP,prob=np.stack(PROB),kl=KL,dtop=DT,
        mechs={nm:mechs[nm] for nm in names})""",
"""    return dict(info=info,names=names,scores=S.astype(np.float32),top=TOP,prob=np.stack(PROB),kl=KL,dtop=DT,
        mechs={nm:mechs[nm] for nm in names},head0=head0,head0_noun=head0_noun)""")

# acquire: collect head0
s=s.replace("""    tech=[];coll={};mech={};names=None;start=monotonic()""",
"""    tech=[];coll={};mech={};head0=[];names=None;start=monotonic()""")
s=s.replace("""                for nm,arr in out['mechs'].items():
                    mech.setdefault(nm,[]).append(arr)""",
"""                for nm,arr in out['mechs'].items():
                    mech.setdefault(nm,[]).append(arr)
                head0.append(out['head0']);hn0.append(out['head0_noun'])""")
s=s.replace("""    tech=[];coll={};mech={};head0=[];names=None;start=monotonic()""",
"""    tech=[];coll={};mech={};head0=[];hn0=[];names=None;start=monotonic()""")
s=s.replace("""                np.savez_compressed(dest/'mech-raw.npz',**{nm:np.concatenate(lst,0) for nm,lst in mech.items()})""",
"""                np.savez_compressed(dest/'mech-raw.npz',**{nm:np.concatenate(lst,0) for nm,lst in mech.items()})
                np.savez_compressed(dest/'head0-raw.npz',head0=np.concatenate(head0,0),head0_noun=np.concatenate(hn0,0))""")
s=s.replace("""        keep('scan-raw.npz','native_field');keep('mech-raw.npz','native_field');keep('technical.json','reproducibility');keep('arm-names.json','reproducibility')
        conclusion=analyse(work,spec,qs)""",
"""        keep('scan-raw.npz','native_field');keep('mech-raw.npz','native_field');keep('head0-raw.npz','native_field');keep('technical.json','reproducibility');keep('arm-names.json','reproducibility')
        conclusion=analyse(work,spec,qs)""")
s=s.replace("""        for name,role in (('scan-raw.npz','native_field'),('mech-raw.npz','native_field'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):""",
"""        for name,role in (('scan-raw.npz','native_field'),('mech-raw.npz','native_field'),('head0-raw.npz','native_field'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):""")
s=s.replace("""    for n in ('conclusion.json','technical.json','arm-names.json','c4-profile.md','scan-raw.npz','mech-raw.npz','case_results.jsonl'):""",
"""    for n in ('conclusion.json','technical.json','arm-names.json','c4-profile.md','scan-raw.npz','mech-raw.npz','head0-raw.npz','case_results.jsonl'):""")

open(p,'w',encoding='utf-8').write(s)
print('PART2_OK',len(s))
