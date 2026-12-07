import io,json
T=r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp'
d=json.load(io.open(T+r'\_run4_conclusion_b.txt',encoding='utf-8'))
sg=d['subgroups_sel'];L=[]
for b,v in sg.items():
    L.append(f"B{b} by_frame wc={v['by_frame']['0'][2]}/{v['by_frame']['1'][2]} by_split={ {k:x[2] for k,x in v['by_split'].items()} }")
    L.append('   by_winner wc: '+json.dumps({k:x for k,x in v['by_winner'].items() if x[0]>0},ensure_ascii=False))
io.open(T+r'\_run4_subgroups_sel.txt','w',encoding='utf-8').write('\n'.join(L))
rows=d['layer_rows']
M=[]
for r in rows:
    M.append(f"B{r['b']} mlp0 KL {r['mlp0_kl']:.3f} wc {r['wc']:.3f} dM {r['dm']:.2f} [{r['dm_lo']:.2f},{r['dm_hi']:.2f}] cat(1/2/3) {r['cat1']:.3f}/{r['cat2']:.3f}/{r['cat3']:.3f} | attn0 KL {r['attn0_kl']:.3f} wc {r['attn0_wc']:.3f} | k78 hi {r['k78_hi']:.3f} k5 hi {r['k5_hi']:.3f} k2 hi {r['k2_hi']:.3f} k1 lo {r['k1_lo']:.3f} k25 hi {r['k25_hi']:.3f}")
io.open(T+r'\_run4_matrix.txt','w',encoding='utf-8').write('\n'.join(M))
