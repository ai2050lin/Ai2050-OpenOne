import io,json,os,glob
from pathlib import Path
OUT=Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_layer_sparsity_v1')
T=r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp'
out={}
out['out_files']=sorted(os.listdir(OUT))
c=json.load(io.open(OUT/'conclusion.json',encoding='utf-8'))
rv=json.load(io.open(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine\run-hvdmn6e9\review.json',encoding='utf-8'))
out['review']={k:rv.get(k) for k in ('status','archive_state','archive_error','server_run_id','elapsed_seconds')}
rc=json.load(io.open(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\routine\run-hvdmn6e9\server-receipt.json',encoding='utf-8'))
out['receipt']={k:rc.get(k) for k in ('archive_state','receipt_sha256','evidence_status','cleanup_allowed','missing_core_roles','plan_sha256','manifest_sha256')}
out['artifacts']=[(a['name'],a['role'],a['retention'],a['size']) for a in rc['artifacts']]
# layer table: selected fields
lt=c['layer_table']
rows=[]
for r in lt:
    rows.append(dict(b=r['layer'],mlp0_kl=r['mlp0']['kl_med'],wc=r['mlp0']['wc'],wc_lo=r['mlp0']['wc_lo'],wc_hi=r['mlp0']['wc_hi'],tc=r['mlp0']['tc'],dm=r['mlp0']['dm_med'],dm_lo=r['mlp0']['dm_lo'],dm_hi=r['mlp0']['dm_hi'],
        cat1=r['mlp0']['category']['1'],cat2=r['mlp0']['category']['2'],cat3=r['mlp0']['category']['3'],kl07=r['mlp0']['kl_over_07'],
        attn0_kl=r['attn0']['kl_med'],attn0_kl_lo=r['attn0']['kl_lo'],attn0_kl_hi=r['attn0']['kl_hi'],attn0_wc=r['attn0']['wc'],attn0_tc=r['attn0']['tc'],
        k78_lo=r['k78']['kl_lo'],k78_hi=r['k78']['kl_hi'],k78_wc=r['k78']['wc'],k5=r['k5']['kl_med'],k5_hi=r['k5']['kl_hi'],k2=r['k2']['kl_med'],k2_hi=r['k2']['kl_hi'],k1=r['k1']['kl_med'],k1_lo=r['k1']['kl_lo'],
        k25_hi=r['k25']['kl_hi'],k25_wc=r['k25']['wc'],spec_lo=r['specificity']['lo'],r78_hi=r['r78']['kl_hi']))
out['layer_rows']=rows
# which layers pass looser/stricter k thresholds
out['k5_layers_hi_le_02']=[r['b'] for r in rows if r['k5_hi']<=.2]
out['k2_layers_hi_le_02']=[r['b'] for r in rows if r['k2_hi']<=.2]
out['k1_layers_lo_le_07']=[r['b'] for r in rows if r['k1_lo']<=.7]
out['k25_max_hi']=max(r['k25_hi'] for r in rows)
out['k25_wc_max']=max(r['k25_wc'] for r in rows)
out['attn0_kl_lo_ge_07_layers']=[r['b'] for r in rows if r['attn0_kl_lo']>=.7]
out['attn0_kl_med']=[(r['b'],r['attn0_kl'],r['attn0_wc'],r['attn0_tc']) for r in rows]
# subgroups for selected layers
sg=c['subgroups'];out['subgroup_layers']=sorted(sg.keys(),key=int)
sel={}
for b in ('10','20','27','30','34','35','37'):
    if b in sg:sel[b]=sg[b]
out['subgroups_sel']=sel
# by-winner winner change for mlp0 at selected layers, compact
comp=[]
for b in sorted(sg,key=int):
    bw=sg[b]['by_winner'];comp.append((b,{k:v[2] for k,v in bw.items() if v[0]>0},sg[b]['by_frame']['0'][2],sg[b]['by_frame']['1'][2]))
out['by_winner_wc_all_layers']=comp
io.open(T+r'\_run4_conclusion_b.txt','w',encoding='utf-8').write(json.dumps(out,ensure_ascii=False,indent=1))
