import io,json
O=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_layer_sparsity_v1'
a=json.load(io.open(O+r'\protocol.attempt1.json',encoding='utf-8'))
b=json.load(io.open(O+r'\protocol.json',encoding='utf-8'))
sa,sb=a['analysis'],b['analysis']
same={k:(sa.get(k)==sb.get(k)) for k in set(sa)|set(sb)}
diff={k:(sa.get(k),sb.get(k)) for k,v in same.items() if not v}
out=dict(scoring_same=sa.get('scoring_sha256')==sb.get('scoring_sha256'),scoring_sha=sb.get('scoring_sha256'),
    entrypoint_old=sa.get('code_sha256'),entrypoint_new=sb.get('code_sha256'),diff_keys=sorted(diff),
    criteria_same=sa.get('criteria')==sb.get('criteria'),selection_same=sa.get('selection')==sb.get('selection'),
    dataset_same=a['dataset']==b['dataset'],acq_same_keys=[k for k in a['acquisition'] if a['acquisition'][k]!=b['acquisition'].get(k)])
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_freeze_compare.txt','w',encoding='utf-8').write(json.dumps(out,ensure_ascii=False,indent=1,default=str))
