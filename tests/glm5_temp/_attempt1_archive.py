import os,io,sys,json,hashlib
O=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_layer_sparsity_v1'
log={}
for a,b in (('protocol.json','protocol.attempt1.json'),('run-location.json','run-location.attempt1.json')):
    src=os.path.join(O,a);dst=os.path.join(O,b)
    assert os.path.exists(src) and not os.path.exists(dst),a
    os.rename(src,dst);log[a]=dict(renamed_to=b,exists_after=os.path.exists(src),dst_exists=os.path.exists(dst))
p=json.load(io.open(os.path.join(O,'protocol.attempt1.json'),encoding='utf-8'))
log['attempt1']={k:p[k] for k in ('method','entrypoint_sha256') if k in p}
log['attempt1']['analysis']=dict(scoring_sha256=p['analysis'].get('scoring_sha256'),code_sha256=p['analysis'].get('code_sha256'),criteria=p['analysis'].get('criteria'))
log['attempt1']['acquisition_keys']=sorted(p['acquisition'].keys())
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_attempt1.txt','w',encoding='utf-8').write(json.dumps(log,ensure_ascii=False,indent=1,default=str))
print(json.dumps(log,ensure_ascii=False,default=str))
