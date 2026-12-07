"""Step B: strong-unit community and causal test at the answer position (B27-B37), cross-fitted by object."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from statistics import NormalDist
from time import monotonic,monotonic_ns
from urllib.parse import urlencode

import numpy as np

REPO=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE=REPO/'tests/gpt5'
sys.path[:0]=[str(HERE),str(HERE.parent/'glm5'),str(REPO)]
from green_source_shape_technical import (CENTER,TOKEN_FILE,MDL,Center,Client,GpuLease,assert_closed,bounded_engine,
    parent_receipt,read,save,digest,file_sha,readback,snapshot,validate_plan,checked_dir)
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine
import unaided_colour_layer_sparsity as prev

lines=prev.lines
J=prev.J
RESULT=REPO/'tests/gpt5/result'
FIXED=prev.FIXED
A_OUT=prev.OUT
OUT=RESULT/'unaided_colour_strong_unit_community_v1'
REH=REPO/'tests/gpt5_temp/unaided_colour_strong_unit_community_rehearsal'
SCRIPT=Path(__file__).resolve()
METHOD='unaided-colour-strong-unit-community.v1'
RUN='unaided-colour-strong-unit-community-v1'
BATCH=12
WIDTH=64
LAYERS=40
NEURONS=17408
S_LAYERS=list(range(27,38))
G_LAYERS=list(range(27,40))
K78=1358
GROUP=32
DRAWS=3
ALWAYS=.90
TOPSEL=5
GTYPES=('gp','gm','g5')
SHAM=(0,13,26,39)
CAP=5400
SEED=2026120301
BOOT=2000
PERM=999
COLORS=prev.COLORS
HIGH=('brown','gray','orange')
LOW=('green','white','yellow','black')
SMOKE_PACKETS=(0,19,20,33)
TH=dict(t2_d=.20,t2_effect=.5,t3_dm=.25,t3_colour=.05,t3_d=.20,t4=.10,t5=.30,sham=.01,grad=16,edge_floor=5.,alpha=.05)
RULE=dict(
 question='在无档案物名问色的答前位置，B27–B37 每层激活最强的 7.8% 单元里，是否存在按归因提名、对色与色之间的选择有因果作用的单元组？',
 material='与 A 步同一归档的 390 道无档案问色题（195 物体×2 问法，固定 12×64 布局）。按物体对半切分（典型色分层、稳定哈希），一半提名、另一半检验，再交换；两折合并为主检验。全部材料此前已开放，不是盲测；单模型 Qwen3-14B 单快照。',
 attribution='原生中间量 A_i=SiLU(G_i)·U_i 在答前位置；s_i=A_i·∂F/∂A_i，F 取 M（基线胜出色组分数减竞争色组分数）为主、首词对数概率为次。反传只走末位路径（前缀 K/V 取基线），逐层倒序，每层一张图。候选池为每题每层 |A| 最大的 1358 个单元。',
 nomination='每折只用提名半的问法 0 题。G⁺：s_i 在题上求和最大的 32 个；G⁻：最小的 32 个；G⁵：每题每层 |s_i| 前 5 的入选次数最多的 32 个；常开集 A_L：进入候选池的题数比例 ≥90% 的单元。匹配组：同层同数量，按常开频率与平均 |A| 最近邻（5 个近邻中按冻结种子抽取），3 次独立抽取。',
 intervention='在留出半的题上，每层每组三种：移除 G；只留 G∪A_L；只留 A_L。每个匹配组做前两种。跨层：对 B27–B37 各层 G⁺ 的并集同时移除、同时只留，配 3 个匹配组与跨层只留 A_L。正对照：B39 绿组、灰组走同一流水线。',
 endpoints='选择终点：ΔM 与首 token 变成另一个色词的比例；格式终点：首 token 仍是十一色词之一；分布终点：全词表 KL（只报告）。判决只用前两类。',
 gates='技术门：基线与归档逐值相等；末批重复前向逐位相等；sham 最大 KL ≤0.01；梯度对实改：随机 20 个高归因（题，层，单元）置零后 ΔF 与 −s_i 同号 ≥16/20；B39 绿组、灰组分支与 A 步归档臂逐值相等；功效达标。任一不过即判技术门未过，不作科学判定。',
 criteria='T2 移除有效应：组减匹配组（3 次平均）的 ΔM 配对差在物体层 d=均值/标准差 ≥0.20、按物体整群自助 95% 下界 >0、33 个主检验内 BH 5%。T3 充分性：只留 G∪A_L 后 |ΔM| 中位数 ≤0.25 logit、色词首 token 率不低于基线 5 个百分点以上、且相对只留 A_L 的配对差 d ≥0.20 下界 >0。T4 支持项：色到色的胜出改变率比匹配组高 ≥10 个百分点且下界 >0。T5：B27–B31 只留 A_L 时，高依赖色（棕灰橙）与低依赖色（绿白黄黑）的十一色胜出改变率之差 ≥30 个百分点且下界 >0。',
 verdict='COMMUNITY-CAUSAL：至少一个提名组同时过 T2、T3，进入 B2 参数级定位。PARTIAL-CAUSAL：有组过 T2 但无组过 T3，B2 只做过 T2 的组。FORMAT-ONLY：无组过选择终点（T2、T4），但有组过格式终点（移除后色词率比匹配组低 ≥10 个百分点且上界 <0，或移除 KL 中位数 ≥0.7），进入 C。NULL：正对照过 T2、功效达标、无提名组过 T2 或 T4，单元社区子路线写入排除集并进入 C。POWER-INSUFFICIENT：无组过选择终点而功效不达标，进入 C 但不进排除集。TECH-FAIL：技术门或正对照未过，修量具不判。判决后不调阈值。',
 positive='正对照 T2 在各自本色胜出题上评（基线胜出色为绿或灰），与 A 步验证范围一致；全体题的结果照常报告。',
 power='二值配对用 tools/power_analysis.py（195 物体，Δ=10 个百分点，p_d=0.10）。连续配对的配对差标准差由排练模式实测，冻结时写入协议；预期效应 0.5 logit，检验力 ≥0.8 才算达标，并报告最小可检效应。',
 scope='只干预答前位置；提名组与匹配组都来自每层最强 7.8% 的候选池。过门只说明这些单元对选色有因果贡献，不证明它们存储颜色。共现图（Louvain）只作描述，不参与判决。')


def sha8(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'little')


def halves(qs):
    seen={}
    for q in qs:
        seen[q['family_id']]=q['expected']
    size={'A':0,'B':0}
    out={}
    for col in COLORS:
        ids=[o for o in sorted(seen) if seen[o]==col]
        ids.sort(key=lambda o: hashlib.sha256(f'{METHOD}|half|{o}'.encode()).hexdigest())
        for o in ids:
            h='A' if size['A']<=size['B'] else 'B'
            out[o]=h
            size[h]+=1
    assert abs(size['A']-size['B'])<=1
    return out


def binary_power():
    spec=importlib.util.spec_from_file_location('power_analysis',REPO/'tools/power_analysis.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    delta=.005
    while module.achieved_power(195,delta,.10)<.8:
        delta+=.0005
    return dict(unit='195 objects (two frames each, cases are paired)',expected_delta=.10,p_d=.10,n_required=module.n_required(.10,.10),
        check=module.check_phase(.10,195,.10),min_detectable_delta=round(delta,4),power_at_min=round(module.achieved_power(195,delta,.10),3))


def cont_power(sd,n,eff=TH['t2_effect']):
    se=sd/np.sqrt(n);power=float(NormalDist().cdf(eff/se-NormalDist().inv_cdf(.95)))
    return dict(sd=round(float(sd),4),n=int(n),effect=eff,power=round(power,3),
        mde=round(float((NormalDist().inv_cdf(.95)+NormalDist().inv_cdf(.8))*se),4),ok=bool(power>=.8))


def provisional_spec(qs):
    sel=read(RESULT/'real_object_color_atlas_v1/plan.json')['analysis']['selection']
    return dict(halves=halves(qs),colors=sel['colors'],choices=sel['choices'],seed=SEED,bootstrap=BOOT,permutations=PERM,thresholds=TH,
        layers=S_LAYERS,gradient_layers=G_LAYERS,pool=K78,group=GROUP,draws=DRAWS,always=ALWAYS,topsel=TOPSEL,high=list(HIGH),low=list(LOW),
        units=prev.groups(),power=binary_power(),expected_cases=len(qs))


def dependencies():
    names=['tests/gpt5/unaided_colour_strong_unit_community.py','tests/gpt5/unaided_colour_layer_sparsity.py',
           'tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py','tests/gpt5/c022_bounded_bf16_reader.py',
           'tests/gpt5/unaided_colour_batch_layout.py','tests/gpt5/result/colour_gradient_groups_v1/frozen-groups.json',
           'tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'tests/gpt5/result/unaided_colour_layer_sparsity_v1/conclusion.json','tests/gpt5/result/unaided_colour_layer_sparsity_v1/case_results.jsonl']
    return {n:file_sha(REPO/n) for n in names}


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','单元社区'),('q','强单元'),('q','社区发现'),('q','交叉拟合'),('q','答前位置'),('q','Goodfire')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={FIXED.name:parent_receipt(cli,FIXED,('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json'))}
    assert all(x['status']=='current_center_verified' for x in parents.values())
    rec=Path(read(A_OUT/'run-location.json')['record'])
    try:
        parents['A step '+rec.name]=parent_receipt(cli,rec,('protocol.json','questions.jsonl','test.py'))
    except Exception as e:  # noqa: BLE001
        parents['A step '+rec.name]=dict(sha256=file_sha(A_OUT/'conclusion.json'),status='local_sha_only',error=type(e).__name__)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},parents={k:v['status'] for k,v in parents.items()}),ensure_ascii=False),flush=True)


def sweep(model,rows,on_layer=None):
    """Fixed 12x64 base forward; returns the per-layer base quantities an answer-position branch needs."""
    t=model.t
    c=prev.setup(model,rows);n=len(rows);Ks=[];Vs=[];hin=[];ang=vis=None
    for b in range(LAYERS):
        with model.block(b) as layer:
            x,k,v,a,y=prev.base_block(model,layer,c)
            Ks.append(k[:n].clone());Vs.append(v[:n].clone());hin.append(x[:n,-1].clone())
            if b==0:
                ang=tuple(e[:n,-1:] for e in model.rope(x,c['position']));vis=c['valid'][:n,None,None,:]
            if on_layer is not None:
                on_layer(b,layer,hin,Ks,Vs,ang,vis)
    return c,n,Ks,Vs,hin,ang,vis


def path(model,layer,h,K,V,ang,vis,units=None,mask=None):
    """One block for the answer position only: baseline prefix K/V plus this position's own Q/K/V."""
    t=model.t;n=h.shape[0]
    q1,k1,v1=model.qkv(layer,h[:,None],ang)
    kk=t.cat((K[:,:,:-1],k1),2);vv=t.cat((V[:,:,:-1],v1),2)
    z=model.attention(layer,q1,kk,vv,vis).reshape(n,1,-1)
    post=h[:,None]+layer.self_attn.o_proj(z)
    hd=layer.post_attention_layernorm(post)
    a=layer.mlp.act_fn(layer.mlp.gate_proj(hd))*layer.mlp.up_proj(hd)
    if units:
        a=a.clone();a[:,:,units]=0
    if mask is not None:
        a=a*mask[:,None,:].to(a.dtype)
    return (post+layer.mlp.down_proj(a))[:,0],a


def run_from(model,start,state,units,Ks,Vs,ang,vis):
    for b in range(start,LAYERS):
        with model.block(b) as layer:
            state=path(model,layer,state,Ks[b],Vs[b],ang,vis,units)[0]
    return state


def margin_of(model,state,choices,win,riv):
    from real_object_color_atlas import logits_info
    sc=logits_info(model.logits(state).float(),choices).cpu().numpy()
    return (sc[np.arange(len(win)),win]-sc[np.arange(len(win)),riv]).astype(np.float64)


def stage1(model,packet,spec,choices,archived,repeat):
    """Base forward and per-layer answer-position attribution."""
    t=model.t;n=packet['real'];rows=packet['rows'];keys=[q['case_id'] for q in rows]
    from real_object_color_atlas import logits_info
    tick=monotonic();c,n_,Ks,Vs,hin,ang,vis=sweep(model,rows);timing=dict(sweep=round(monotonic()-tick,2));tick=monotonic()
    base=model.logits(c['x'][:n,-1].cuda());bf=base.float();lp=bf.log_softmax(-1)
    S0=logits_info(base,choices).cpu().numpy();top0=bf.argmax(-1).cpu().numpy()
    ar=np.arange(n);win=S0.argmax(1);tmp=S0.copy();tmp[ar,win]=-np.inf;rival=tmp.argmax(1)
    G=len(G_LAYERS)
    pool=np.zeros((n,G,K78),np.int32);Ap=np.zeros((n,G,K78),np.float16);sMp=np.zeros((n,G,K78),np.float16);sLp=np.zeros((n,G,K78),np.float16)
    full=np.zeros((n,G,NEURONS),np.float32)
    ar_t=t.arange(n,device='cuda');win_t=t.tensor(win.astype(np.int64),device='cuda')
    riv_t=t.tensor(rival.astype(np.int64),device='cuda');top_t=t.tensor(top0.astype(np.int64),device='cuda')
    with t.enable_grad():
        for b in reversed(G_LAYERS):
            li=b-27
            h=hin[b].clone().requires_grad_(True)
            with model.block(b) as layer:
                layer.requires_grad_(False)
                out,a=path(model,layer,h,Ks[b],Vs[b],ang,vis)
                if b==39:
                    lg=model.logits(out).float()
                    sc=t.stack([lg[:,ids].logsumexp(-1) for ids in choices],-1)
                    FM=sc[ar_t,win_t]-sc[ar_t,riv_t];FL=lg[ar_t,top_t]-lg.logsumexp(-1)
                    gM=t.autograd.grad(FM.sum(),out,retain_graph=True)[0]
                    gL=t.autograd.grad(FL.sum(),out)[0]
                for o,g in enumerate((gM,gL)):
                    dx,da=t.autograd.grad(out,(h,a),grad_outputs=g,retain_graph=(o==0))
                    assert t.isfinite(dx).all().item() and t.isfinite(da).all().item(),f'nonfinite gradient at B{b}'
                    s=(a[:,0].detach().float()*da[:,0].float())
                    ix=a[:,0].detach().float().abs().topk(K78,dim=-1).indices
                    pool[:,li]=ix.cpu().numpy()
                    if o==0:
                        Ap[:,li]=a[:,0].detach().float().gather(1,ix).cpu().numpy().astype(np.float16)
                        sMp[:,li]=s.gather(1,ix).cpu().numpy().astype(np.float16)
                        full[:,li]=s.cpu().numpy()
                    else:
                        sLp[:,li]=s.gather(1,ix).cpu().numpy().astype(np.float16)
                    if o==0:gM=dx
                    else:gL=dx
    cands=[]
    for b in G_LAYERS:
        i=sha8(f'{METHOD}|gradcheck|{keys[0]}|{b}')%n;li=b-27;units=pool[i,li]
        u=int(units[int(np.abs(full[i,li,units]).argmax())])
        cands.append(dict(layer=b,case=i,unit=u,s=round(float(full[i,li,u]),5)))
    timing.update(candidates=round(monotonic()-tick,2))
    info=dict(n=n,timing=timing,archive_exact=int(sum(S0[i].tolist()==archived[keys[i]]['scores'][0] and int(top0[i])==archived[keys[i]]['top'][0] for i in range(n))))
    if repeat:
        c2=prev.setup(model,rows)
        for b in range(LAYERS):
            with model.block(b) as layer:
                prev.base_block(model,layer,c2)
        again=model.logits(c2['x'][:n,-1].cuda())
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    return dict(pool=pool,A=Ap,sM=sMp,sL=sLp,scores=S0,top=top0.astype(np.int64),prob=lp.gather(1,top_t[:,None])[:,0].exp().cpu().numpy(),cands=cands,info=info)


def layer_stats(idx,a,s):
    N=idx.shape[0]
    freq=np.bincount(idx.ravel(),minlength=NEURONS)/N
    mabs=np.bincount(idx.ravel(),weights=np.abs(a.astype(np.float32)).ravel(),minlength=NEURONS)/N
    ssum=np.bincount(idx.ravel(),weights=s.astype(np.float32).ravel(),minlength=NEURONS)
    return freq,mabs,ssum


def top_by_sum(ssum,positive,k=GROUP):
    order=np.lexsort((np.arange(NEURONS),-ssum if positive else ssum))
    return order[:k]


def top_by_count(idx,s,k=GROUP):
    sel=np.argsort(-np.abs(s),axis=1,kind='stable')[:,:TOPSEL]
    counts=np.bincount(np.take_along_axis(idx,sel,1).ravel(),minlength=NEURONS)
    return np.lexsort((np.arange(NEURONS),-counts))[:k]


def match(G,cand,freq,mabs,seed):
    """Same layer, same count; nearest neighbours on always-on frequency and mean |A|."""
    rng=np.random.default_rng(seed);cand=np.asarray(cand);floor=.5/max(1,len(cand))
    p=np.clip(freq[cand],floor,1.-1e-6)
    x=np.stack([np.log(p/(1-p)),np.log(mabs[cand]+1e-6)],1)
    sd=x.std(0);z=(x-x.mean(0))/np.where(sd>0,sd,1.)
    used=set(int(v) for v in G);out=[]
    for u in G:
        pu=np.clip(freq[u],floor,1.-1e-6)
        g=(np.array([np.log(pu/(1-pu)),np.log(mabs[u]+1e-6)])-x.mean(0))/np.where(sd>0,sd,1.)
        d=((z-g)**2).sum(1);avail=np.array([int(v) not in used for v in cand])
        if not avail.any():
            out.append(int(cand[rng.integers(len(cand))]))
            continue
        d[~avail]=np.inf;k=min(5,int(avail.sum()))
        near=np.argsort(d,kind='stable')[:k]
        pick=int(cand[near[rng.integers(k)]]);out.append(pick);used.add(pick)
    return sorted(out)


def zs(X):
    N=X.shape[0];c=X.sum(0);O=X.T@X;p=c/N;E=N*np.outer(p,p);V=E*(1-np.outer(p,p))
    Z=(O-E)/np.sqrt(np.where(V>0,V,1.))
    np.fill_diagonal(Z,0.)
    return Z,O


def graph(P,cases,spec):
    Xs=[]
    for b in spec['layers']:
        li=b-27;idx=P['pool'][cases,li];s=P['sM'][cases,li].astype(np.float32)
        sel=np.argsort(-np.abs(s),axis=1,kind='stable')[:,:spec['topsel']]
        units=np.take_along_axis(idx,sel,1);nodes=np.unique(units);col={int(u):i for i,u in enumerate(nodes)}
        X=np.zeros((len(cases),len(nodes)),np.float32)
        X[np.repeat(np.arange(len(cases)),spec['topsel']),np.array([col[int(u)] for u in units.ravel()])]=1.
        Xs.append((b,X))
    rng=np.random.default_rng(spec['seed']+3);null=[]
    for _ in range(spec['permutations']):
        best=-np.inf
        for b,X in Xs:
            Z,O=zs(np.take_along_axis(X,rng.random(X.shape).argsort(0),0))
            i,j=np.triu_indices(X.shape[1],1);el=O[i,j]>=5
            if el.any():
                best=max(best,float(Z[i,j][el].max()))
        null.append(best)
    null=np.array(null);finite=null[np.isfinite(null)]
    q95=float(np.quantile(finite,.95)) if finite.size else 0.
    thr=max(spec['thresholds']['edge_floor'],q95)
    import networkx as nx
    out=dict(threshold=round(thr,3),null_max_z=dict(q50=round(float(np.quantile(finite,.5)),3) if finite.size else None,q95=round(q95,3),
        max=round(float(finite.max()),3) if finite.size else None,undefined=int((~np.isfinite(null)).sum())),layers={})
    edges=nx.Graph()
    for b,X in Xs:
        Z,O=zs(X);i,j=np.triu_indices(X.shape[1],1);el=O[i,j]>=5
        keep=el&(Z[i,j]>=thr);good=el&(Z[i,j]>=8.)
        out['layers'][str(b)]=dict(nodes=int(X.any(0).sum()),pairs_eligible=int(el.sum()),edges=int(keep.sum()),edges_goodfire_z8=int(good.sum()),
            z_max=round(float(Z[i,j][el].max()),3) if el.any() else None)
        for a,c,o in zip(i[keep],j[keep],O[i,j][keep]):
            edges.add_weighted_edges_from([(f'B{b}:{int(a)}',f'B{b}:{int(c)}',float(o))])
    comm={}
    for res in (.5,1.,2.):
        if edges.number_of_edges():
            parts=nx.community.louvain_communities(edges,seed=spec['seed'],resolution=res,weight='weight')
            sizes=sorted((len(p) for p in parts),reverse=True)
            comm[str(res)]=dict(modularity=round(float(nx.community.modularity(edges,parts,weight='weight')),4),n=len(parts),sizes=sizes[:12],n_single=sum(s==1 for s in sizes))
        else:
            comm[str(res)]=dict(modularity=None,n=0,sizes=[],n_single=0)
    out['communities']=comm
    return out


def nominate(P,spec,qs):
    half=spec['halves'];frames=np.array([q['frame'] for q in qs]);hs=np.array([half[q['family_id']] for q in qs])
    out={}
    for fold,(nomh,held) in enumerate((('A','B'),('B','A'))):
        cases=np.flatnonzero((frames==0)&(hs==nomh));assert len(cases)>0
        layers={};cross=dict(gp={},always={},matched={f'gp{d}':{} for d in range(spec['draws'])})
        for b in spec['layers']:
            li=b-27;freq,mabs,ssum=layer_stats(P['pool'][cases,li],P['A'][cases,li],P['sM'][cases,li])
            idx=P['pool'][cases,li];s=P['sM'][cases,li].astype(np.float32)
            groups=dict(gp=top_by_sum(ssum,True),gm=top_by_sum(ssum,False),g5=top_by_count(idx,s))
            always=np.flatnonzero(freq>=spec['always']);cand=np.flatnonzero(freq>0)
            matched={g:[match(groups[g],cand,freq,mabs,sha8(f'{METHOD}|match|{fold}|{b}|{g}|{d}')) for d in range(spec['draws'])] for g in GTYPES}
            layers[str(b)]=dict(groups={g:v.tolist() for g,v in groups.items()},always=always.tolist(),
                matched={g+f'{d}':v for g,ms in matched.items() for d,v in enumerate(ms)},
                covariates={g:dict(freq=round(float(freq[v].mean()),3),mabs=round(float(mabs[v].mean()),3)) for g,v in groups.items()})
            cross['gp'][str(b)]=groups['gp'].tolist();cross['always'][str(b)]=always.tolist()
            for d in range(spec['draws']):
                cross['matched'][f'gp{d}'][str(b)]=matched['gp'][d]
        li=12;freq,mabs,_=layer_stats(P['pool'][cases,li],P['A'][cases,li],P['sM'][cases,li]);cand=np.flatnonzero(freq>0)
        pos={g:dict(units=[int(u) for u in spec['units'][g][1]],
            matched=[match(spec['units'][g][1],cand,freq,mabs,sha8(f'{METHOD}|match|{fold}|39|{g}|{d}')) for d in range(spec['draws'])]) for g in ('green','gray')}
        out[str(fold)]=dict(nominated_on=nomh,held_out=held,cases=int(len(cases)),layers=layers,cross=cross,pos=pos,graph=graph(P,cases,spec))
    return out


def arm_specs(nom,half,n):
    """(name, start layer, kind, units, extra, fold) for every arm; rows outside the held-out half pass through unchanged."""
    arms=[]
    for f in ('0','1'):
        for b in S_LAYERS:
            L=nom[f]['layers'][str(b)]
            for g in GTYPES:
                arms+=[(f'rem:{b}:{g}:{f}',b,'rem',L['groups'][g],None,f),(f'keep:{b}:{g}:{f}',b,'keep',L['groups'][g],L['always'],f)]
                for d in range(DRAWS):
                    arms+=[(f'remc{d}:{b}:{g}:{f}',b,'rem',L['matched'][f'{g}{d}'],None,f),
                           (f'keepc{d}:{b}:{g}:{f}',b,'keep',L['matched'][f'{g}{d}'],L['always'],f)]
            arms.append((f'al:{b}:{f}',b,'keep',[],L['always'],f))
        X=nom[f]['cross']
        arms+=[(f'xrem:{f}',27,'xrem',X['gp'],None,f),(f'xkeep:{f}',27,'xkeep',X['gp'],X['always'],f),(f'xal:{f}',27,'xkeep',{},X['always'],f)]
        for d in range(DRAWS):
            arms+=[(f'xremc{d}:{f}',27,'xrem',X['matched'][f'gp{d}'],None,f),(f'xkeepc{d}:{f}',27,'xkeep',X['matched'][f'gp{d}'],X['always'],f)]
        for g in ('green','gray'):
            arms.append((f'pos:{g}:rem:{f}',39,'rem',nom[f]['pos'][g]['units'],None,f))
            for d in range(DRAWS):
                arms.append((f'pos:{g}:remc{d}:{f}',39,'rem',nom[f]['pos'][g]['matched'][d],None,f))
    arms+=[(g,39,'units',nom['0']['pos'][g]['units'],None,None) for g in ('green','gray')]
    arms+=[(f'sham@{b}',b,'none',None,None,None) for b in SHAM]
    assert len({a[0] for a in arms})==len(arms)
    return arms


def arm_names(nom):
    return ['base']+[a[0] for a in arm_specs(nom,['A'],1)]


def stage2(model,packet,spec,choices,archived,nom,repeat,cands=()):
    """Base forward plus every intervention arm on the answer position; the gradient-check branches ride the same sweep."""
    t=model.t;n=packet['real'];rows=packet['rows'];keys=[q['case_id'] for q in rows]
    half=[spec['halves'][q['family_id']] for q in rows]
    held={f:t.tensor([bool(half[i]) and half[i]==nom[f]['held_out'] for i in range(n)],device='cuda') for f in ('0','1')}
    def mask_rem(f,units):
        m=t.ones((n,NEURONS),dtype=t.bfloat16,device='cuda')
        m[:,units]=t.where(held[f][:,None],0.,1.).expand(n,len(units)).to(t.bfloat16)
        return m
    def mask_keep(f,always,units):
        m=t.ones((n,NEURONS),device='cuda')
        m[held[f]]=0.
        m[:,sorted(set(always)|set(units))]=1.
        return m.to(t.bfloat16)
    def make(br,b):
        k=br['kind']
        if k=='rem':return mask_rem(br['fold'],br['units']) if b==br['start'] else None
        if k=='keep':return mask_keep(br['fold'],br['extra'],br['units']) if b==br['start'] else None
        if k=='xrem':return mask_rem(br['fold'],br['units'][str(b)]) if b in S_LAYERS else None
        if k=='xkeep':return mask_keep(br['fold'],br['extra'][str(b)],br['units'].get(str(b),[])) if b in S_LAYERS else None
        return None
    arms=[dict(name=nm,start=st,kind=k,units=u,extra=e,fold=f,state=None) for nm,st,k,u,e,f in arm_specs(nom,half,n)]
    chk=[dict(cd,sham=None,edit=None) for cd in cands]
    state=dict(passes=0)
    def on_layer(b,layer,hin,Ks,Vs,ang,vis):
        for br in arms:
            if b>=br['start']:
                if br['start']==b:br['state']=hin[b]
                br['state']=path(model,layer,br['state'],Ks[b],Vs[b],ang,vis,br['units'] if br['kind']=='units' else None,make(br,b))[0]
                state['passes']+=1
        for cd in chk:
            if b>=cd['layer']:
                if b==cd['layer']:cd['sham']=hin[b];cd['edit']=hin[b]
                cd['sham']=path(model,layer,cd['sham'],Ks[b],Vs[b],ang,vis)[0]
                cd['edit']=path(model,layer,cd['edit'],Ks[b],Vs[b],ang,vis,[cd['unit']])[0]
    c,n_,Ks,Vs,hin,ang,vis=sweep(model,rows,on_layer)
    names=arm_names(nom)
    assert names==['base']+[br['name'] for br in arms]
    base=model.logits(c['x'][:n,-1].cuda());bf=base.float();lp=bf.log_softmax(-1);top0=bf.argmax(-1);bt=bf.gather(1,top0[:,None])[:,0]
    def summ(lg):
        lf=lg.float();lq=lf.log_softmax(-1)
        return (t.stack([lf[:,ids].logsumexp(-1) for ids in choices],-1).cpu().numpy(),lf.argmax(-1).cpu().numpy().astype(np.int64),
            lq.gather(1,top0[:,None])[:,0].exp().cpu().numpy(),(lp.exp()*(lp-lq)).sum(-1).cpu().numpy(),(lf.gather(1,top0[:,None])[:,0]-bt).cpu().numpy())
    cols=[summ(base)]+[summ(model.logits(br['state'].cuda())) for br in arms]
    S,TOP,PROB,KL,DT=(np.stack(x) for x in zip(*cols))
    shams=[i for i,nm in enumerate(names) if nm.startswith('sham@')]
    info=dict(n=n,passes=state['passes'],archive_exact=int(sum(S[0,i].tolist()==archived[keys[i]]['scores'][0] and int(TOP[0,i])==archived[keys[i]]['top'][0] for i in range(n))),
        sham_max_kl=float(max(KL[i].max() for i in shams)),sham_max_abs_dtop=float(max(np.abs(DT[i]).max() for i in shams)))
    if repeat:
        c2=prev.setup(model,rows)
        for b in range(LAYERS):
            with model.block(b) as layer:
                prev.base_block(model,layer,c2)
        again=model.logits(c2['x'][:n,-1].cuda())
        info.update(repeat_equal=bool(t.equal(again,base)),repeat_max_abs=float((again.float()-bf).abs().max()))
    w0=S[0].argmax(1);tmp=S[0].copy();tmp[np.arange(n),w0]=-np.inf;r0=tmp.argmax(1);check=[]
    for cd in chk:
        fs=margin_of(model,cd['sham'],choices,w0,r0);fe=margin_of(model,cd['edit'],choices,w0,r0)
        check.append(dict(layer=cd['layer'],case_id=keys[cd['case']],unit=cd['unit'],s=cd['s'],dF=round(float(fe[cd['case']]-fs[cd['case']]),5)))
    return dict(info=info,names=names,scores=S.astype(np.float32),top=TOP,prob=PROB,kl=KL.astype(np.float32),dtop=DT.astype(np.float32),check=check)


def effect(E,obj,draws,mask=None):
    """Object-level mean effect with a cluster (object) bootstrap interval and a one-sided paired t p-value."""
    from scipy import stats
    E=np.asarray(E,float)
    if mask is None:mask=np.ones(len(E),bool)
    mask=np.asarray(mask,bool)
    if mask.sum()<3:return dict(n=int(mask.sum()),objects=int(mask.sum()),mean=None,sd=None,d=None,lo=None,hi=None,p=None)
    w=obj(E*mask)/np.maximum(obj(mask.astype(float)),1e-12);has=obj(mask.astype(float))>0
    o=w[has];Fo=len(o);sd=float(o.std(ddof=1));m=float(o.mean())
    md=mask[draws].astype(float);bs=(E[draws]*md).sum(1)/np.maximum(md.sum(1),1)
    lo,hi=np.quantile(bs,[.025,.975])
    p=float(stats.t.cdf(-m/(sd/np.sqrt(Fo)+1e-12),Fo-1)) if m>0 and sd>0 else 1.
    return dict(n=int(mask.sum()),objects=int(Fo),mean=round(m,4),sd=round(sd,4),d=round(m/sd,3) if sd>0 else 0.,lo=round(float(lo),4),hi=round(float(hi),4),p=round(p,5))


def bh(ps,alpha):
    m=len(ps);ps=np.array(ps,float);order=np.argsort(ps);adj=ps[order]*m/(np.arange(m)+1)
    adj=np.minimum.accumulate(adj[::-1])[::-1];rej=np.zeros(m,bool);rej[order]=adj<=alpha
    return [bool(x) for x in rej]


def decide(groups,tech_ok,pos_ok,power_ok,formal):
    both=[k for k,g in groups.items() if g['T2'] and g['T3']]
    rem=[k for k,g in groups.items() if g['T2']]
    sel=[k for k,g in groups.items() if g['T2'] or g['T4']]
    fmt=[k for k,g in groups.items() if g['format_pass']]
    if not formal:v='技术门未过（试跑）'
    elif not tech_ok:v='TECH-FAIL（技术门）'
    elif not pos_ok:v='TECH-FAIL（正对照）'
    elif both:v='COMMUNITY-CAUSAL'
    elif rem:v='PARTIAL-CAUSAL'
    elif fmt:v='FORMAT-ONLY'
    elif not power_ok:v='POWER-INSUFFICIENT'
    else:v='NULL'
    nxt={'COMMUNITY-CAUSAL':'B2：对同时过 T2、T3 的组做参数级定位','PARTIAL-CAUSAL':'B2 只对过 T2 的组做参数级定位',
         'FORMAT-ONLY':'C（请求触发的检索算子）；单元社区子路线进排除集','NULL':'C；单元社区子路线写入排除集，禁止再开',
         'POWER-INSUFFICIENT':'C；记功效不足，子路线不进排除集'}.get(v,'修量具，不判')
    return dict(verdict=v,selection_pass=sel,both=both,removal_only=[k for k in rem if k not in both],format_groups=fmt,
        exclude_subroute=v in ('NULL','FORMAT-ONLY'),next_step=nxt)


def analyse(work,spec,qs):
    work=Path(work)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    names=read(work/'arm-names.json');tech=read(work/'technical.json');nom=read(work/'nomination.json');th=spec['thresholds']
    a_arch={r['case_id']:r for r in lines(A_OUT/'case_results.jsonl')}
    assert names==arm_names(nom) and raw['case_ids'].tolist()==[q['case_id'] for q in qs]
    S=raw['scores'].transpose(1,0,2).astype(np.float32);KL=raw['kl'].transpose(1,0).astype(np.float32)
    TOP=raw['top'].astype(np.int64).transpose(1,0);PROB=raw['prob'].transpose(1,0).astype(np.float32)
    C,A=KL.shape;ar=np.arange(C);idx=lambda nm:names.index(nm)
    base=S[:,0];win=base.argmax(1);tmp=base.copy();tmp[ar,win]=-np.inf;rival=tmp.argmax(1);Mb=base[ar,win]-base[ar,rival]
    Ma=np.take_along_axis(S,win[:,None,None].repeat(A,1),2)[:,:,0]-np.take_along_axis(S,rival[:,None,None].repeat(A,1),2)[:,:,0]
    DM=Ma-Mb[:,None]
    cids=np.array(sorted(set(sum(spec['choices'],[]))))
    CC=np.isin(TOP,cids)&(TOP!=TOP[:,[0]]);CW=np.isin(TOP,cids);WC=S.argmax(-1)!=win[:,None]
    half=[spec['halves'][q['family_id']] for q in qs]
    fold=np.array([0 if nom['0']['held_out']==h else 1 for h in half])
    def pick(X,fmt):
        return np.where(fold==0,X[:,idx(fmt.format(f='0'))],X[:,idx(fmt.format(f='1'))])
    fam=np.array([q['family_id'] for q in qs]);objects=sorted(set(fam));members=[np.flatnonzero(fam==f) for f in objects];F=len(objects)
    flat=np.concatenate(members);owner=np.concatenate([np.full(len(m),j) for j,m in enumerate(members)]);cnt=np.bincount(owner,minlength=F)
    off=np.concatenate(([0],np.cumsum(cnt)[:-1]))
    rng=np.random.default_rng(spec['seed'])
    ob=rng.integers(0,F,size=(spec['bootstrap'],F))
    draws=flat[off[ob]+(rng.random(ob.shape)*cnt[ob]).astype(np.int64)]  # whole objects, one uniformly drawn frame each
    def obj(X):
        return np.bincount(owner,weights=X.astype(np.float64),minlength=F)/cnt
    frames=np.array([q['frame'] for q in qs]);groups={}
    base_cw=float(CW[:,0].mean())
    for b in spec['layers']:
        for g in GTYPES:
            R=f'{b}:{g}:{{f}}'
            r=pick(DM,f'rem:{R}');rc=[pick(DM,f'remc{d}:{R}') for d in range(spec['draws'])]
            kp=pick(DM,f'keep:{R}');al=pick(DM,f'al:{b}:{{f}}')
            cr=pick(CC,f'rem:{R}');cc=[pick(CC,f'remc{d}:{R}') for d in range(spec['draws'])]
            wr=pick(CW,f'rem:{R}');wc=[pick(CW,f'remc{d}:{R}') for d in range(spec['draws'])]
            e2=effect(np.mean(rc,0)-r,obj,draws);e4=effect(cr-np.mean(cc,0),obj,draws);fr=effect(wr-np.mean(wc,0),obj,draws);e3=effect(kp-al,obj,draws)
            kl_r=float(np.median(pick(KL,f'rem:{R}')));kl_k=float(np.median(pick(KL,f'keep:{R}')))
            row=dict(kl_rem_med=round(kl_r,4),kl_keep_med=round(kl_k,4),dm_rem_med=round(float(np.median(r)),3),
                dm_keep_abs_med=round(float(np.median(np.abs(kp))),3),dm_alone_abs_med=round(float(np.median(np.abs(al))),3),
                colour_rate_rem=round(float(wr.mean()),3),colour_rate_keep=round(float(pick(CW,f'keep:{R}').mean()),3),
                colour_to_colour_rem=round(float(cr.mean()),3),T2_effect=e2,T4_effect=e4,format_effect=fr,T3_vs_alone=e3)
            row['T2']=bool(e2['d'] is not None and e2['d']>=th['t2_d'] and e2['lo']>0)
            row['T4']=bool(e4['mean'] is not None and e4['mean']>=th['t4'] and e4['lo']>0)
            row['T3']=bool(row['dm_keep_abs_med']<=th['t3_dm'] and row['colour_rate_keep']>=base_cw-th['t3_colour'] and e3['d'] is not None and e3['d']>=th['t3_d'] and e3['lo']>0)
            row['format_pass']=bool((fr['mean'] is not None and fr['mean']<=-th['t4'] and fr['hi']<0) or kl_r>=.7)
            row['by_frame']={str(f):dict(rem_dm_med=round(float(np.median(r[frames==f])),3),T2_mean=round(float((np.mean(rc,0)-r)[frames==f].mean()),4),n=int((frames==f).sum())) for f in sorted(set(frames.tolist()))}
            groups[f'B{b}:{g}']=row
    keys=[(b,g) for b in spec['layers'] for g in GTYPES]
    for (b,g),ok in zip(keys,bh([groups[f'B{b}:{g}']['T2_effect']['p'] for b,g in keys],th['alpha'])):
        groups[f'B{b}:{g}']['T2_bh']=bool(ok)
        if not ok:groups[f'B{b}:{g}']['T2']=False
    t5={}
    hi=np.isin(win,[spec['colors'].index(c) for c in spec['high']]);lo=np.isin(win,[spec['colors'].index(c) for c in spec['low']])
    for b in range(27,32):
        X=pick(WC.astype(float),f'al:{b}:{{f}}');hd=hi[draws];ld=lo[draws]
        diff=float(X[hi].mean()-X[lo].mean());rh=(X[draws]*hd).sum(1)/np.maximum(hd.sum(1),1);rl=(X[draws]*ld).sum(1)/np.maximum(ld.sum(1),1)
        l,h=np.quantile(rh-rl,[.025,.975])
        t5[str(b)]=dict(high=round(float(X[hi].mean()),3),low=round(float(X[lo].mean()),3),diff=round(diff,3),lo=round(float(l),3),hi=round(float(h),3),
            n_high=int(hi.sum()),n_low=int(lo.sum()),T5=bool(diff>=th['t5'] and l>0))
    XK=pick(DM,'xkeep:{f}');XA=pick(DM,'xal:{f}')
    cross=dict(rem=effect(np.mean([pick(DM,f'xremc{d}:{{f}}') for d in range(spec['draws'])],0)-pick(DM,'xrem:{f}'),obj,draws),keep=effect(XK-XA,obj,draws),
        kl_rem_med=round(float(np.median(pick(KL,'xrem:{f}'))),4),kl_keep_med=round(float(np.median(pick(KL,'xkeep:{f}'))),4),
        dm_keep_abs_med=round(float(np.median(np.abs(XK))),3),colour_rate_keep=round(float(pick(CW,'xkeep:{f}').mean()),3),
        colour_rate_rem=round(float(pick(CW,'xrem:{f}').mean()),3))
    pos={}
    for g in ('green','gray'):
        own=win==spec['colors'].index(g)
        E=np.mean([pick(DM,f'pos:{g}:remc{d}:{{f}}') for d in range(spec['draws'])],0)-pick(DM,f'pos:{g}:rem:{{f}}')
        pos[g]=dict(own_objects=int(sum(1 for m in members if own[m].any())),own_cases=int(own.sum()),T2_own=effect(E,obj,draws,own),T2_all=effect(E,obj,draws),
            kl_rem_med=round(float(np.median(pick(KL,f'pos:{g}:rem:{{f}}'))),4))
    pos_ok=all(pos[g]['T2_own']['d'] is not None and pos[g]['T2_own']['d']>=th['t2_d'] and pos[g]['T2_own']['lo']>0 for g in pos)
    gg={}
    for g in ('green','gray'):
        a=idx(g);elig=exact=0
        for i,q in enumerate(qs):
            old=a_arch.get(q['case_id'],{}).get('arms',{}).get(g)
            if old:
                elig+=1
                exact+=int(round(float(KL[i,a]),4)==old[0] and round(float(DM[i,a]),3)==old[1] and int(TOP[i,a])==old[2] and round(float(PROB[i,a]),5)==old[3] and int(S[i,a].argmax())==old[4])
        gg[g]=dict(exact=exact,eligible=elig)
    cands=read(work/'grad-check.json')
    pickn=np.random.default_rng(spec['seed']+7).choice(len(cands),size=min(20,len(cands)),replace=False)
    agree=int(sum(np.sign(cands[i]['dF'])==np.sign(-cands[i]['s']) and cands[i]['dF']!=0 for i in pickn))
    agree_all=round(float(np.mean([np.sign(c['dF'])==np.sign(-c['s']) and c['dF']!=0 for c in cands])),4) if cands else None
    tech_ok=bool(tech['archive_exact']==tech['archive_total']==spec['expected_cases'] and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham']
        and agree>=th['grad'] and all(v['exact']==v['eligible'] and v['eligible']>0 for v in gg.values()))
    sds=[groups[f'B{b}:{g}']['T2_effect']['sd'] for b,g in keys if groups[f'B{b}:{g}']['T2_effect']['sd']]
    power_c=cont_power(float(np.median(sds)),F) if sds else cont_power(2.0,F)
    frozen=spec.get('power_continuous')
    power_ok=bool(frozen['ok']) if frozen else power_c['ok']
    verdict=decide(groups,tech_ok,pos_ok,power_ok,formal=len(qs)==390)
    a_step=read(A_OUT/'conclusion.json')
    technical=dict(tech,group_archive=gg,grad_sign=dict(agree=agree,total=int(len(pickn)),agree_all=agree_all,candidates=len(cands)))
    conclusion=dict(schema='unaided-colour-strong-unit-community.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(technical).items() if k!='per_packet'},technical_passed=tech_ok,positive_control_passed=pos_ok,
        base=dict(cases=C,objects=F,colour_rate=round(base_cw,4),median_margin=round(float(np.median(Mb)),4),winner_counts={c:int((win==j).sum()) for j,c in enumerate(spec['colors'])}),
        power=dict(binary=spec['power'],continuous=power_c,frozen=frozen,power_ok=power_ok),verdict=J(verdict),groups=J(groups),T5=t5,cross=J(cross),
        positive_control=J(pos),goodfire_layer_necessity={str(b):dict(mlp0_kl_med=a_step['layer_table'][b]['mlp0']['kl_med']) for b in spec['layers']},
        nomination=dict(always_sizes={f:[len(nom[f]['layers'][str(b)]['always']) for b in spec['layers']] for f in ('0','1')},
            graph={f:dict(threshold=nom[f]['graph']['threshold'],null_max_z=nom[f]['graph']['null_max_z'],
                edges=[nom[f]['graph']['layers'][str(b)]['edges'] for b in spec['layers']],edges_goodfire_z8=[nom[f]['graph']['layers'][str(b)]['edges_goodfire_z8'] for b in spec['layers']],
                communities=nom[f]['graph']['communities']) for f in ('0','1')}),
        gpu_seconds=tech['seconds'],synthetic=False)
    assert len(json.dumps(conclusion,ensure_ascii=False).encode('utf-8'))<60000,'conclusion must stay under the 64 KB archive limit'
    profile=['# 强单元社区与因果检验（答前位置，B27–B37，按物体交叉拟合）','',
        '|层|组|常开集 A/B|移除 KL 中位|移除 ΔM 中位|组−匹配 ΔM d [95%]|T2|色到色 差 [95%]|T4|只留组 |ΔM| 中位|色词率|T3|','|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for b in spec['layers']:
        for g in GTYPES:
            r=groups[f'B{b}:{g}'];e=r['T2_effect'];c=r['T4_effect']
            profile.append(f"|B{b}|{g}|{len(nom['0']['layers'][str(b)]['always'])}/{len(nom['1']['layers'][str(b)]['always'])}|{r['kl_rem_med']:.3f}|{r['dm_rem_med']:.3f}|{e['d']} [{e['lo']}, {e['hi']}]|"
                f"{'过' if r['T2'] else '—'}|{c['mean']} [{c['lo']}, {c['hi']}]|{'过' if r['T4'] else '—'}|{r['dm_keep_abs_med']:.3f}|{r['colour_rate_keep']:.3f}|{'过' if r['T3'] else '—'}|")
    (work/'community-profile.md').write_text('\n'.join(profile)+'\n',encoding='utf-8')
    with (work/'case_results.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=q['case_id'],noun=q['noun'],frame=q['frame'],split=q['split'],family_id=q['family_id'],expected=q['expected'],
                base=dict(top=int(TOP[i,0]),prob=round(float(PROB[i,0]),5),scores=[round(float(x),4) for x in S[i,0]],winner=spec['colors'][win[i]],rival=spec['colors'][rival[i]]),
                arms={nm:[round(float(KL[i,a]),4),round(float(DM[i,a]),3),int(TOP[i,a]),round(float(PROB[i,a]),5),int(S[i,a].argmax())] for a,nm in enumerate(names) if a})
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    save(work/'conclusion.json',conclusion)
    return conclusion


def rehearsal_questions():
    return [q for i in SMOKE_PACKETS for q in prev.packets(lines(FIXED/'questions.jsonl'))[i]['rows']]


def acquire(rehearsal=False):
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    if rehearsal:
        packs=[p for i,p in enumerate(prev.packets(lines(FIXED/'questions.jsonl'))) if i in SMOKE_PACKETS]
        qs=[q for p in packs for q in p['rows']];dest=REH;dest.mkdir(parents=True,exist_ok=True);spec=provisional_spec(qs)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
        assert spec['halves']==halves(qs) and spec['expected_cases']==len(qs)
        packs=prev.packets(qs);dest=Path(os.environ['AI2050_TEST_WORK_DIR'])
    choices=spec['choices'];archived={r['case_id']:r for r in lines(FIXED/'case_results.jsonl')}
    start=monotonic();info1=[];info2=[]
    print(f'Loading BF16 engine; {len(packs)} packets; rehearsal={rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.no_grad():
        model=bounded_engine(Engine)()
        try:
            coll={};done=0;check=[];cands=[]
            for index,packet in enumerate(packs):
                tick=monotonic();out=stage1(model,packet,spec,choices,archived,index==len(packs)-1)
                info=out['info']|dict(stage=1,packet=index,split=packet['split'],seconds=round(monotonic()-tick,2))
                info1.append(J(info));cands.append(out['cands']);print(json.dumps(J(info),ensure_ascii=False),flush=True)
                done+=out['pool'].shape[0]
                for key in ('pool','A','sM','sL'):
                    coll.setdefault(key,[]).append(out[key])
                if not rehearsal:
                    np.savez(dest/'grad-partial.npz',**{k:np.concatenate(v,0) for k,v in coll.items()},case_ids=np.array([q['case_id'] for q in qs[:done]]))
                progress('attribution',index+1,len(packs),start,model)
            P={k:np.concatenate(v,0) for k,v in coll.items()}
            if not rehearsal:np.savez_compressed(dest/'grad-raw.npz',**P,case_ids=np.array([q['case_id'] for q in qs]))
            nom=nominate(P,spec,qs);save(dest/'nomination.json',nom)
            print(json.dumps(dict(nomination=dict(always_sizes={f:[len(nom[f]['layers'][str(b)]['always']) for b in spec['layers']] for f in ('0','1')},
                threshold=[nom[f]['graph']['threshold'] for f in ('0','1')],edges=[[nom[f]['graph']['layers'][str(b)]['edges'] for b in spec['layers']] for f in ('0','1')])),ensure_ascii=False),flush=True)
            coll={};names=None;done=0
            for index,packet in enumerate(packs):
                tick=monotonic();out=stage2(model,packet,spec,choices,archived,nom,index==len(packs)-1,cands[index])
                info=out['info']|dict(stage=2,packet=index,split=packet['split'],seconds=round(monotonic()-tick,2),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),ms_per_pass=round(1000*(monotonic()-tick)/max(1,out['info']['passes']),2))
                info2.append(J(info));check+=out['check'];print(json.dumps(J(info),ensure_ascii=False),flush=True)
                assert names is None or names==out['names'];names=out['names']
                done+=out['scores'].shape[1]
                for key in ('scores','top','prob','kl','dtop'):
                    coll.setdefault(key,[]).append(out[key])
                if not rehearsal:
                    np.savez(dest/'scan-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},case_ids=np.array([q['case_id'] for q in qs[:done]]))
                progress('interventions',index+1,len(packs),start,model)
            np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},case_ids=np.array([q['case_id'] for q in qs]))
            save(dest/'arm-names.json',names);save(dest/'grad-check.json',check)
        finally:
            model.close()
    reps=[x for x in info2 if 'repeat_equal' in x]
    summary=dict(packets=len(packs),rows=len(qs),seconds=round(monotonic()-start,1),stage1_seconds=round(sum(x['seconds'] for x in info1),1),
        stage2_seconds=round(sum(x['seconds'] for x in info2),1),archive_exact=sum(x['archive_exact'] for x in info2),archive_total=sum(x['n'] for x in info2),
        repeat_equal=bool(reps) and all(x['repeat_equal'] for x in reps),repeat_max_abs=max([x['repeat_max_abs'] for x in reps] or [0.]),
        sham_max_kl=max(x['sham_max_kl'] for x in info2),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in info2),
        cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),passes=sum(x['passes'] for x in info2),
        ms_per_pass=round(float(np.mean([x['ms_per_pass'] for x in info2])),2),arms=len(names),per_packet=info1+info2)
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def rehearsal():
    """Full record-mode path on four packets: attribution, nomination, every arm, analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','community-profile.md','rehearsal.json'):
        if (REH/stale).exists():(REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',str(SCRIPT),'acquire','--rehearsal'],timeout=3600,check=True)
    qs=rehearsal_questions()
    conclusion=analyse(REH,provisional_spec(qs),qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        technical_passed=conclusion['technical_passed'],verdict=conclusion['verdict']['verdict']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],technical_passed=conclusion['technical_passed'],
        verdict=conclusion['verdict'],power_continuous=conclusion['power']['continuous']),ensure_ascii=False),flush=True)
    return 0


def selftest():
    qs=lines(FIXED/'questions.jsonl');h=halves(qs)
    assert len(h)==195 and abs(sum(v=='A' for v in h.values())-98)<=1
    rng=np.random.default_rng(0);C=60
    planted=np.zeros(NEURONS);planted[10:42]=5.;planted[50:82]=-5.
    P=dict(A=np.abs(rng.normal(size=(C,13,K78))).astype(np.float16),sM=np.zeros((C,13,K78),np.float16),sL=np.zeros((C,13,K78),np.float16),pool=np.zeros((C,13,K78),np.int32))
    for i in range(C):
        for li in range(13):
            perm=rng.permutation(np.concatenate((np.arange(1000),1000+rng.choice(NEURONS-1000,K78-1000,replace=False))))
            P['pool'][i,li]=perm;P['sM'][i,li]=planted[perm]
    idx=rng.permutation(np.arange(NEURONS)[:K78])[None,:].repeat(12,0);s=np.zeros((12,K78),np.float32)
    for j in range(5):s[:,int(np.flatnonzero(idx[0]==90+j)[0])]=9.*(1 if j%2 else -1)
    assert set(top_by_count(idx,s)[:5])==set(range(90,95))
    spec=provisional_spec(qs[:60]);nom=nominate(P,spec,qs[:60]);L=nom['0']['layers']['27']
    assert set(L['groups']['gp'])==set(range(10,42)) and set(L['groups']['gm'])==set(range(50,82))
    assert set(range(1000)).issubset(L['always'])
    for g in GTYPES:
        for d in range(DRAWS):
            m=L['matched'][f'{g}{d}']
            assert len(m)==GROUP and len(set(m))==GROUP and not set(m)&set(L['groups'][g]) and set(m)<=set(range(NEURONS))
    assert all(nom[f]['graph']['threshold']>=TH['edge_floor'] for f in ('0','1'))
    one=dict(T2=True,T3=True,T4=False,format_pass=False);none=dict(T2=False,T3=False,T4=False,format_pass=False)
    assert decide({'B27:gp':one},True,True,True,True)['verdict']=='COMMUNITY-CAUSAL'
    assert decide({'B27:gp':one|dict(T3=False)},True,True,True,True)['verdict']=='PARTIAL-CAUSAL'
    assert decide({'B27:gp':none|dict(format_pass=True)},True,True,True,True)['verdict']=='FORMAT-ONLY'
    assert decide({'B27:gp':none},True,True,True,True)['verdict']=='NULL'
    assert decide({'B27:gp':none},True,True,False,True)['verdict']=='POWER-INSUFFICIENT'
    assert decide({'B27:gp':one},True,False,True,True)['verdict'].startswith('TECH-FAIL')
    assert decide({'B27:gp':one},True,True,True,False)['verdict'].startswith('技术门')
    assert cont_power(1.0,195)['ok'] and not cont_power(8.0,195)['ok']
    names=arm_names(nom)
    assert len(names)==len(set(names)) and len(names)==1+2*(11*25+9+8)+2+4
    print(json.dumps(dict(selftest='ok',halves={v:list(h.values()).count(v) for v in ('A','B')},always=len(L['always']),
        threshold=[nom[f]['graph']['threshold'] for f in ('0','1')],arms=len(names),decisions=7),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');old=read(FIXED/'protocol.json');acq=old['acquisition']
    shutil.copyfile(FIXED/'questions.jsonl',OUT/'questions.jsonl')
    qs=lines(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    assert sha==old['dataset']['questions_file_sha256'] and len(qs)==390 and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(len(q['input_ids'])<=WIDTH for q in qs) and len({q['case_id'] for q in qs})==390
    code=file_sha(SCRIPT);reh=read(REH/'conclusion.json')
    spec=provisional_spec(qs)|dict(power_continuous=cont_power(reh['power']['continuous']['sd'],195),rules=RULE,parents=proof['parents'],
        budget_gpu_seconds=CAP,dependencies=dependencies(),smoke_packets=list(SMOKE_PACKETS))
    plan=old|dict(title='无档案物名问色：答前位置强单元的社区与因果检验（按物体交叉拟合）',
        objective=RULE['question'],principle=RULE['attribution']+' '+RULE['intervention'],
        hypothesis='B27–B37 答前强单元里存在按归因提名的单元组，在留出物体上去掉后 M 下降，且只留该组加常开单元仍保住选择（选择终点，而非仅格式）。',
        alternatives='这些单元只维持答案是色词的格式；或作用分散在大量弱单元上，任何 32 单元组与同层同频同幅的匹配组无法区分；或 B27–B31 的非强单元写入对棕灰橙胜出的题更关键。',
        criteria=RULE['gates']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-strong-unit-community',revision='v1',case_count=390,exposure=RULE['material']),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,questions_file_sha256=sha,
            generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=G_LAYERS,readouts=['answer'],boundary=RULE['intervention'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=390,scoring_sha256=digest(RULE)[:16],power=spec['power_continuous'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


def launch():
    assert not (OUT/'run-location.json').exists() and (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');cli=client()
    assert proof['matches'][METHOD]['total']==0 and not [k for k in cli.request('/runs?method='+METHOD+'&limit=40')['items'] if k['state']!='failed'],\
        'a non-failed run under this method already exists'
    plan=read(OUT/'protocol.json');acq=plan['acquisition'];spec=plan['analysis']['selection']
    assert snapshot(MDL)==acq['model_snapshot'] and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    st=read(REH/'technical.json');rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['technical_passed'],'record-mode rehearsal must pass on the current script'
    load=st['seconds']-st['stage1_seconds']-st['stage2_seconds']
    projected=load+(st['stage1_seconds']+st['stage2_seconds'])/len(SMOKE_PACKETS)*34
    assert projected<CAP*.5,f'projected run time {projected:.0f} s exceeds half the cap'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='Phase 3764 预注册的 B 步：在归档的固定 12×64 布局上，对 390 道无档案问色题在答前位置做归因，按物体对半交叉拟合提名 B27–B37 最强 7.8% 单元中的 32 单元组，并在留出半上做移除、只留与匹配组对照；正对照为 B39 绿组、灰组。中心无同口径运行。排练模式已在 4 个技术包（36 题）上走过完整路径，其输出只用于技术门与连续终点的配对差标准差（冻结前写入协议），未据此改动任何阈值；36 题上的判决结构按设计记为试跑，不作科学结论。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def worker():
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(qp.parent/'protocol.json');spec=plan['analysis']['selection'];qs=lines(qp)
    assert file_sha(qp)==plan['dataset']['questions_file_sha256'] and file_sha(Path(__file__))==plan['entrypoint_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items())
    declared={}
    def keep(name,role,retention=None):
        declared[name]=dict(path=name,role=role,retention=retention or ('important' if role=='native_field' else 'core'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=list(declared.values())))
    shutil.copyfile(OUT/'centre-search.json',work/'centre-search.json');keep('centre-search.json','reproducibility')
    start=monotonic()
    try:
        print(f'Starting single serial GPU worker with {CAP} s wall cap.',flush=True)
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire'],timeout=CAP,check=True)
        elapsed=monotonic()-start
        for name,role in (('grad-raw.npz','native_field'),('scan-raw.npz','native_field'),('grad-check.json','reproducibility'),
                          ('nomination.json','reproducibility'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):
            keep(name,role)
        conclusion=analyse(work,spec,qs);keep('community-profile.md','derived')  # case_results.jsonl is declared by the runner (duplicate manifest paths are rejected)
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in (('grad-raw.npz','native_field'),('scan-raw.npz','native_field'),('grad-check.json','reproducibility'),('nomination.json','reproducibility'),
                          ('technical.json','reproducibility'),('arm-names.json','reproducibility')):
            if (work/name).is_file():
                keep(name,role)
        prior=read(work/'conclusion.json') if (work/'conclusion.json').exists() else {}
        save(work/'conclusion.json',prior|dict(technical_failure=fail))
        raise


def read_back():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    receipt=read(record/'server-receipt.json')
    assert receipt['run_id']==loc['run_id'] and receipt['readback_verified']
    center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    readback(center,OUT,RUN,receipt)
    for n in ('conclusion.json','technical.json','arm-names.json','nomination.json','community-profile.md','scan-raw.npz','grad-raw.npz','grad-check.json','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def report():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    spec=read(record/'protocol.json')['analysis']['selection'];qs=lines(record/'questions.jsonl')
    conclusion=analyse(work,spec,qs)
    print(json.dumps(J(conclusion['verdict']),ensure_ascii=False,indent=1),flush=True)


if __name__=='__main__':
    if sys.argv[1] in ('worker','acquire'):
        worker() if sys.argv[1]=='worker' else acquire('--rehearsal' in sys.argv)
    else:
        sys.exit({'search':search,'freeze':freeze,'launch':launch,'readback':read_back,'selftest':selftest,'report':report,'rehearsal':rehearsal}[sys.argv[1]]())
