import os,io,json
O=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_layer_sparsity_v1'
log={}
for a,b in (('protocol.json','protocol.attempt4.json'),('run-location.json','run-location.attempt3.json')):
    src=os.path.join(O,a);dst=os.path.join(O,b)
    if os.path.exists(src):
        assert not os.path.exists(dst),a
        os.rename(src,dst);log[a]=dict(renamed_to=b)
    else:
        log[a]='already moved'
log['files']=sorted(os.listdir(O))
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_attempt34.txt','w',encoding='utf-8').write(json.dumps(log,ensure_ascii=False,indent=1))
print(json.dumps(log,ensure_ascii=False))
