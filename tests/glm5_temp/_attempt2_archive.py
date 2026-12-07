import os,io,json
O=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_layer_sparsity_v1'
log={}
for a,b in (('protocol.json','protocol.attempt2.json'),('run-location.json','run-location.attempt2.json')):
    src=os.path.join(O,a);dst=os.path.join(O,b)
    assert os.path.exists(src) and not os.path.exists(dst),a
    os.rename(src,dst);log[a]=dict(renamed_to=b,dst_exists=os.path.exists(dst))
p=json.load(io.open(os.path.join(O,'protocol.attempt2.json'),encoding='utf-8'))
log['attempt2']=dict(scoring_sha256=p['analysis']['scoring_sha256'],code_sha256=p['analysis']['code_sha256'])
log['run2']=json.load(io.open(os.path.join(O,'run-location.attempt2.json'),encoding='utf-8'))
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_attempt2.txt','w',encoding='utf-8').write(json.dumps(log,ensure_ascii=False,indent=1))
print(json.dumps(log,ensure_ascii=False))
