"""Paired requirements, all on identical objects at one dose. Added after seeing low teaching success."""
from p4653_geometry import *
q=read(B/'qualification.json')
check_write(B,10<<20)
out={}
for t in tags:
    ds=q['dirs'];strict=np.array([o['strict'] for o in ds])
    p=B/(t[0]+'3')
    w=np.load(p/'effects.npz')['y'].argmax(-1)
    v=np.load(B/(t[0]+'4')/'steps.npz')['base'].argmax(-1)
    dose=np.load(p/'cal.npz')['pick']
    g=w==1
    teach=g[:,:,0];eng=teach&g[:,:,1]
    safe=(w[:,:,6:]==v[None,:,6:]).all(-1)
    out[t]={}
    for key,valid in dict(teach=teach,enBoth=eng,enBothSafe=eng&safe,enBothZh=eng&g[:,:,2],enBothEs=eng&g[:,:,4],allSix=g[:,:,:6].all(-1),fullProtection=g[:,:,:6].all(-1)&safe).items():
        def objs(a):return [q['items'][d['a']]['names'][0]for d,m in zip(ds,a&strict)if m]
        a=objs(valid[dose,np.arange(len(ds))]);b=objs(valid.any(0))
        out[t][key]=dict(selected=a,any=b)
        print(t,key,len(a),len(b))
    print(t,out[t]['enBothSafe'])
write(B/'funnel.json',out)
