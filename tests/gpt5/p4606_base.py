from p4605_learn import *
V6=P/'p4606'
REF6='da2415b62933d924f955719f2cd087995038b6cd37f108784e686ca8de69c948'
SD=U/'share1/local'
LD=U/'learn1/local'
SR=U/'replay3/local'
def names6():
    check(U/'final.json',REF6)
    check_write(V6,26*2**30)
    for k,h in jsonread(U/'final.json')['files'].items():check(ROOT/k,h)
    doc,panel=get64()
    check(R98/'final.json',parents[R98])
    check(R98/'panel.json',jsonread(R98/'final.json')['files'][(R98/'panel.json').relative_to(ROOT).as_posix()])
    choices=jsonread(R98/'panel.json')['rows']
    seen={a['id']for p in doc['pairs']for a in p['ab']}
    text={name.lower()for p in doc['pairs']for a in p['ab']for name in a['names']}
    pool=defaultdict(dict)
    for r in choices:
        if r['id'] not in seen and r['name'].lower() not in text and max(map(len,r['inputs']))<=33:
            pool[r['id']][r['form']]=r
    use=sorted([k for k,v in pool.items()if 0 in v and 1 in v],key=lambda k:hashlib.sha256(('4606/'+k).encode()).hexdigest())[:64]
    need(len(use)==64,'64')
    ext=[pool[k][j] for k in use for j in (0,1)]
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    need(all(tok.encode(s).ids==q for r in ext for s,q in zip(r['texts'],r['inputs'])),'tokenizer')
    sel,pairs,z,ix,_,far=ids5()
    need(not (V6/'panel.json').exists(),'exists')
    save(V6/'panel.json',dict(sel=sel.tolist(),z=z.tolist(),external=ext,source=REF6,material=sha(R/'panel.json'),p98=sha(R98/'panel.json'),protocol=sha(V6/'protocol.md')))
    print(len(use),len(set(r['family']for r in ext)))
def start6(tag,func,**kwargs):
    check_write(V6,16*2**30)
    check(U/'final.json',REF6)
    p=initial82(tag);old=jsonread(SD.parent/'offline_plan.json')
    need(old['snapshot']==p['snapshot'] and old['choices']==p['choices'],'snapshot')
    p['code'].update(old['code'])
    p.update(phase=4606,parent=REF6,design=dict(material=sha(R/'panel.json'),panel=sha(V6/'panel.json'),protocol=sha(V6/'protocol.md'),offline=True,**kwargs))
    p['environment'].update(weight_change='B7 fixed P4605, reversible B19')
    for x in Path(__file__).parent.glob('p4606_*.py'):p['code'][x.name]=sha(x)
    b.gpu.__globals__['D']=V6;b.gpu(p,func)
def ok6(tag):
    d=V6/tag/'local';p=jsonread(d.parent/'offline_plan.json');ix=jsonread(d/'index.json')
    need(ix['state']=='completed' and p['phase']==4606 and p['parent']==REF6 and p['offline'],'stage')
    check(d.parent/'offline_plan.json',ix['plan'])
    for k in ('panel','protocol'):check(V6/('panel.json' if k=='panel'else 'protocol.md'),p['design'][k])
    for k,h in ix['files'].items():check(d/k,h)
    for k,h in p['code'].items():check(Path(__file__).with_name(k),h)
    return d
def cuda(x):return t.from_numpy(np.ascontiguousarray(x)).cuda()
def design6():
    sel,pairs,z,ix,_,far=ids5()
    pick=(16*np.arange(32)[:,None]+tp).ravel()
    return ix[pick],np.repeat(z,6),np.linalg.norm(np.load(R/'plan.npz')['norms'][8,sel],axis=0)
def steps6():
    return ['fixed1','fixed2','adapt1','adapt2','XY','YX']
if __name__=='__main__':names6()
