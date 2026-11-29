"""Native B26/H36 key-attention swap and matched B39 rescue on confirmed card routes."""
from collections import defaultdict
import time
import numpy as np
import torch
import real_object_color_atlas as B
from real_object_color_material import COLORS
from long_color_binding import progress

def examine(m,qs,s,records,w,route):
    from congeneric_flower_reference import ci
    by={r['case_id']:r for r in records};bs=s['batch'];width=s['width'];units=s['candidates']['units'];head=36;group=head//m.groups
    arms=['native','head','rotate','restore','rescue','rescue_rotate'];chunks=[];tic=time.monotonic()
    for j in range(0,len(qs),bs):
        part=qs[j:j+bs];padded=part+[part[-1]]*(bs-len(part));ids=torch.full((bs,width),m.tok.pad_token_id,device='cuda',dtype=torch.long)
        valid=torch.zeros_like(ids,dtype=torch.bool);places=[]
        for i,q in enumerate(padded):
            n=len(q['input_ids']);ids[i,-n:]=torch.tensor(q['input_ids'],device='cuda');valid[i,-n:]=True;places.append([width-n+k for k in q['key_positions']])
        chunks.append(dict(rows=part,p=torch.tensor(places,device='cuda'),x={'native':m.decoder.embed_tokens(ids).cpu()},v=valid,raw={}))
    ix=torch.arange(bs,device='cuda');triangle=torch.ones(width,width,dtype=torch.bool,device='cuda').tril()
    for b in range(40):
        with m.block(b) as layer:
            for c in chunks:
                vmask=c['v'];pos=(vmask.cumsum(-1)-1).masked_fill(~vmask,0);mask=vmask[:,None,None,:]&triangle;following={}
                for tag,state in c['x'].items():
                    x=state.cuda();q,k,v=m.qkv(layer,x,m.rope(x,pos));z=m.attention(layer,q,k,v,mask).reshape_as(x);post=x+layer.self_attn.o_proj(z)
                    def finish(p):
                        h=layer.post_attention_layernorm(p);g=layer.mlp.gate_proj(h);u=layer.mlp.up_proj(h);a=layer.mlp.act_fn(g)*u
                        return p+layer.mlp.down_proj(a),g,u,a
                    if b==26:
                        assert tag=='native'
                        probs=((q[:,head,-1,None,:].float()@k[:,group].float().transpose(-1,-2))*128**-.5).masked_fill(~vmask[:,None],-torch.inf).softmax(-1)[:,0]
                        i1,i2=c['p'].T;weights=torch.stack([probs[ix,i1],probs[ix,i2]],-1)
                        delta=(weights[:,1]-weights[:,0])[:,None]*(v[ix,group,i1].float()-v[ix,group,i2].float())
                        sl=slice(head*128,(head+1)*128);original=z[:,-1,sl].clone();ze=z.clone();ze[:,-1,sl]=(original.float()+delta).to(z.dtype)
                        changed=x+layer.self_attn.o_proj(ze);ds=changed[:,-1].float()-post[:,-1].float()
                        # Reuse the clean prefix. Only the final readout position is changed.
                        modified=post.clone();modified[:,-1]=changed[:,-1];rot=post.clone();rot[:,-1]=(post[:,-1].float()+B.rotate(ds)).to(post.dtype)
                        ze[:,-1,sl]=original;back=x+layer.self_attn.o_proj(ze)
                        c['raw'].update(weights=weights.cpu().numpy(),channels=original.float().cpu().numpy(),head_dose=B.norm_pair(post[:,-1],modified[:,-1],rot[:,-1]))
                        for nm,p in [('native',post),('head',modified),('rotate',rot),('restore',back)]:following[nm]=finish(p)[0].cpu()
                    elif b==39:
                        y,g,u,a=finish(post);following[tag]=y[:,-1].contiguous().cpu()
                        if tag in ('native','head'):
                            c['raw'][tag+'_gua']=torch.stack([t[:,-1,units] for t in (g,u,a)],-1).float().cpu().numpy()
                        if tag=='native':clean=a[:,-1,units].clone()
                        if tag=='head':
                            ar=a.clone();ar[:,-1,units]=clean;recovered=post[:,-1]+layer.mlp.down_proj(ar)[:,-1]
                            dd=recovered.float()-y[:,-1].float();control=(y[:,-1].float()+B.rotate(dd)).to(y.dtype)
                            c['raw']['rescue_dose']=B.norm_pair(y[:,-1],recovered,control)
                            following['rescue']=recovered.cpu();following['rescue_rotate']=control.cpu()
                    else:following[tag]=m.residual(layer,x,z).cpu()
                c['x']=following
        if b==0 or (b+1)%5==0:progress('held '+route+' true-key path',b+1,40,tic,m)
    out=defaultdict(list);case_ids=[];groups=defaultdict(lambda:defaultdict(list))
    for c in chunks:
        raw=c['raw'];local={k:m.logits(c['x'][k].cuda()) for k in arms};n=len(c['rows'])
        restored=(local['native']==local['restore']).all(-1)&(c['x']['native'].cuda()==c['x']['restore'].cuda()).all(-1)
        ss={k:B.logits_info(v,s['choices']).cpu().numpy() for k,v in local.items()};tops={k:v.argmax(-1).tolist() for k,v in local.items()}
        for k,v in raw.items():out[k].append(v[:n])
        for i,q in enumerate(c['rows']):
            k=q['case_id'];r=by[k];case_ids.append(k)
            def dose_ok(d):return d[0]>=.01 and .95<=d[1]/d[0]<=1.05
            head_d=raw['head_dose'][i];res_d=raw['rescue_dose'][i]
            matched=bool(np.array_equal(np.array(r['color_scores']),ss['native'][i]) and r['first_token_id']==tops['native'][i])
            ok=bool(restored[i]) and matched and bool(dose_ok(head_d))
            h=COLORS.index(q['expected']);other=COLORS.index(q['other_color'])
            a={nm:dict(margin=float(ss[nm][i,h]-ss[nm][i,other]),top=tops[nm][i]) for nm in arms}
            r['intervention']=dict(key_positions=q['key_positions'],head_mass=raw['weights'][i].tolist(),restored=bool(restored[i]),native_matches_behavior=matched,head_valid=ok,head_doses=head_d.tolist(),rescue_doses=res_d.tolist(),arms=a)
            groups['head',q['frame']][q['family_id']].append((ok,a['rotate']['margin']-a['head']['margin']))
            if q['color']=='green':groups['green_rescue',q['frame']][q['family_id']].append((ok and bool(dose_ok(res_d)),a['rescue']['margin']-a['rescue_rotate']['margin']))
    summary={}
    for stat in ('head','green_rescue'):
        for layout in (0,3):
            g=groups[stat,layout];eff=[sum(x[1] for x in v)/len(v) for v in g.values() if all(x[0] for x in v)];bound=ci(eff)
            summary[f'{stat}/{layout}']=dict(genera=len(g),valid=len(eff),ci99=bound,mean=float(np.mean(eff)) if eff else None,passed=bool(bound and len(eff)>=max(12,.8*len(g)) and bound[0]>0))
    name='head-path-'+route+'.npz'
    np.savez_compressed(w/name,ids=case_ids,units=units,**{k:np.concatenate(v,axis=0) for k,v in out.items()})
    hp=all(summary['head/'+str(i)]['passed'] for i in (0,3))
    return name,dict(measured=len(qs),cells=summary,head_passed=hp,green_rescue_passed=hp and all(summary['green_rescue/'+str(i)]['passed'] for i in (0,3)))
