from p4603_base import *
O=P/'p4604'
ref64='a0195b06d5e29959556efcb3255004d82e3a951138cc4bfc56dc87317df2f1e8'
arm=['none','right','wrong','sham','two']
def panel64():
    check_write(O,22*2**30);doc=material62()
    check(E/'final.json',ref64)
    for k,h in jsonread(E/'final.json')['files'].items():check(ROOT/k,h)
    pairs=doc['pairs'];keys=defaultdict(list)
    for i,q in enumerate(pairs):
        keys[q['family']].append((hashlib.sha256(('4604/'+'/'.join(v['id']for v in q['ab'])).encode()).hexdigest(),i))
    chosen=sorted(min(v)[1]for v in keys.values())
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    neutral=[]
    for q in pairs:
        for prefix in ['Species list\n','Index of botanical names.\nEntry\n']:
            for v in q['ab']:
                for name,tok0 in zip(v['names'],v['token']):
                    s=prefix+name;ids=tok.encode(s).ids;start=len(tok.encode(prefix).ids)
                    need(ids[start:]==tok0 and len(ids)<=33,'neutral')
                    neutral.append(dict(text=s,ids=ids,start=start,end=len(ids)))
    need(len(chosen)==32 and chosen[23]<82<=chosen[24],'groups')
    need(not (O/'panel.json').exists(),'exist')
    save(O/'panel.json',dict(indices=chosen,neutral=neutral))
    save(O/'initial.json',dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),protocol=sha(O/'protocol.md'),panel=sha(O/'panel.json'),source=ref64,code=sha(Path(__file__))))
    print(chosen)
def get64():
    z=jsonread(O/'initial.json')
    for k,f in [('protocol',O/'protocol.md'),('panel',O/'panel.json'),('code',Path(__file__))]:check(f,z[k])
    return material62(),jsonread(O/'panel.json')
def launch(tag,fn,**kw):
    doc,panel=get64();check_write(O,22*2**30)
    p=initial82(tag);old=jsonread(E/'grad1/offline_plan.json')
    need(old['snapshot']==p['snapshot'] and old['choices']==p['choices'],'identity')
    p['code'].update(old['code'])
    p.update(phase=4604,parent=sha(O/'initial.json'),design=dict(material=sha(R/'panel.json'),offline=True,**kw))
    p['environment'].update(weight_change='reversible B7 and B19 low rank updates')
    for x in Path(__file__).parent.glob('p4604_*.py'):p['code'][x.name]=sha(x)
    b.gpu.__globals__['D']=O;b.gpu(p,fn)
def valid(tag):
    d=O/tag/'local';ix=jsonread(d/'index.json');p=jsonread(d.parent/'offline_plan.json')
    need(p['phase']==4604 and p['offline']and ix['state']=='completed','stage')
    check(d.parent/'offline_plan.json',ix['plan']);check(O/'initial.json',p['parent'])
    for k,h in ix['files'].items():check(d/k,h)
    for k,h in p['code'].items():check(Path(__file__).with_name(k),h)
    return d
def groups64():
    doc,panel=get64();sel=panel['indices'];pairs=[doc['pairs'][i]for i in sel]
    return np.array(sel),pairs,np.array([[p['new'],7]for p in pairs])
def free(fn):return {k:h.cell_contents for k,h in zip(fn.__code__.co_freevars,fn.__closure__)}
if __name__=='__main__':panel64()
