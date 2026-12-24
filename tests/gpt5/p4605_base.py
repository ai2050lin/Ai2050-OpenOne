from p4604_associate2 import *
U=P/'p4605'
REF='72b0dfa32d870de5bf464dc66327423eac885f0e2610a82c54f5c23b85b6c7a1'
def launch5(tag,fn,**kw):
    check_write(U,18*2**30);check(O/'final.json',REF)
    doc,panel=get64()
    p=initial82(tag);old=jsonread(O/'assoc2/offline_plan.json')
    need(old['snapshot']==p['snapshot'] and old['choices']==p['choices'],'identity')
    p['code'].update(old['code'])
    p.update(phase=4605,parent=REF,design=dict(material=sha(R/'panel.json'),protocol=sha(U/'protocol.md'),offline=True,**kw))
    p['environment'].update(weight_change='reversible shared B7 and B19')
    for x in Path(__file__).parent.glob('p4605_*.py'):p['code'][x.name]=sha(x)
    b.gpu.__globals__['D']=U;b.gpu(p,fn)
def ok5(tag):
    d=U/tag/'local';ix=jsonread(d/'index.json');p=jsonread(d.parent/'offline_plan.json')
    need(p['phase']==4605 and p['offline']and ix['state']=='completed'and p['parent']==REF,'stage')
    check(d.parent/'offline_plan.json',ix['plan']);check(U/'protocol.md',p['design']['protocol'])
    for k,h in ix['files'].items():check(d/k,h)
    for k,h in p['code'].items():check(Path(__file__).with_name(k),h)
    return d
def ids5():
    sel,pairs,Z=groups64()
    far=np.setdiff1d(np.arange(101),sel)[:16]
    ix=lambda arr,rr:(arr[:,None]*16+rr).ravel()
    return sel,pairs,np.where(np.arange(32)%2,7,Z[:,0]),ix(sel,np.arange(16)),ix(np.arange(82),[0,3,6,9]),ix(far,np.arange(16))
def freeze5():
    check(O/'final.json',REF)
    for k,h in jsonread(O/'final.json')['files'].items():check(ROOT/k,h)
    check_write(U,18*2**30)
    sel,pairs,z,ix,train,far=ids5()
    need(len({tuple(l) for p in get64()[0]['pairs']for a in p['ab']for l in a['token']})==404,'duplicate')
    save(U/'panel.json',dict(indices=sel.tolist(),colors=z.tolist(),far=far[::16].__floordiv__(16).tolist(),parent=REF,protocol=sha(U/'protocol.md')))
if __name__=='__main__':freeze5()
