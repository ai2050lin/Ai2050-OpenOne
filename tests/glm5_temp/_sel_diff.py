import io,json
O=r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_layer_sparsity_v1'
a=json.load(io.open(O+r'\protocol.attempt1.json',encoding='utf-8'))['analysis']['selection']
b=json.load(io.open(O+r'\protocol.json',encoding='utf-8'))['analysis']['selection']
d={k:(a.get(k),b.get(k)) for k in set(a)|set(b) if a.get(k)!=b.get(k)}
if 'dependencies' in d:
    da,db=d['dependencies'];d['dependencies']={k:(da.get(k),db.get(k)) for k in set(da)|set(db) if da.get(k)!=db.get(k)}
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_sel_diff.txt','w',encoding='utf-8').write(json.dumps(d,ensure_ascii=False,indent=1,default=str))
