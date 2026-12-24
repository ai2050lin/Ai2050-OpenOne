"""Read-only numerical audit against the raw 3-reference and native position arrays."""
from p4600_geometry import *
def compare(a,b):
    need(np.allclose(a,b,rtol=1e-6,atol=2.e-9),f'compare {a} {b}')
def material60(rows):
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    used=set(jsonread(D/'panel.json')['used'])
    need(len(rows)==104 and len(set(x['target']['family']for x in rows))==64,'panel')
    need(len(set(x['target']['id']for x in rows))==len(rows),'id')
    source={u['code']:u for u in csv.DictReader(SOURCE.open(encoding='utf-8-sig'))}
    dev={(w['id'],w['family'],w['form'],w['text'].split('\n')[2]) for w in panel96('dev')[0]}
    for r in rows:
        a=r['target'];refs=r['refs']
        need(a['family']not in used and len(set(x['family']for x in refs))==3,'families')
        rec=source[a['id']]
        need(HUES[r['gold']]==rec['color'] and rec['family']==a['family'],'hue')
        need(a['name'] in ([rec['taxon']] if not a['form'] else [x[0]for x in json.loads(rec['aliases']) if x[1]=='common']),'name')
        need(all((w['id'],w['family'],w['form'],w['name'])in dev for w in refs),'dev')
        for q in [a]+refs:
            need(q['form']==a['form'],'identity')
            for j,(pref,post)in enumerate(frames):
                ids=q['inputs'][j]
                need(ids==tk.encode(pref+q['name']+post).ids and len(ids)==len(a['token'])+12 and ids[5:-7]==q['token'],'input')
    print('materials verified')
def checkstates(dr,rows):
    sizes=np.array([len(v['ids'])-5 for v in inputs60()]);offs=np.r_[0,sizes.cumsum()]
    raw={l:np.load(dr/f'hs{l}.npy',mmap_mode='r')for l in (0,8,14)}
    traces=np.load(dr/'trace.npz')
    for s in (0,8):
        measured=[]
        for i in range(0,len(sizes),2):
            u,v=offs[i],offs[i+2];m=sizes[i]-7
            def state(l):return raw[l][u:v].astype(float).reshape(2,-1,5120)
            t0,t1=state(14);a,b0=state(s)
            delta=.5*((t0-a)-(t1-b0))
            measured.append([np.mean(delta[:m]**2),np.mean(delta[m:]**2)])
        compare(np.array(measured),traces[f'{s}_31_13'][:,:,4])
    print('position and state denominators verified')
def audit(tag):
    dr=valid(tag);rows=jsonread(D/'panel.json')['panel'];material60(rows)
    H=readscores(dr,rows)
    stored=jsonread(D/'scores.json')['all'];z=stored['arms']
    fam=np.array([u['target']['family']for u in rows])
    def avg(x):return float(np.mean([x[fam==k].mean()for k in sorted(set(fam))]))
    loss={}
    for k,h in zip(labels60,H):
        diff=h-H[0];e=diff-diff.sum(-1,keepdims=True)/11
        loss[k]=avg(e*e);compare(loss[k],z[k]['mse'])
        idx=np.argmax(h,axis=-1)
        agree=(idx.min(2)==idx.max(2))
        compare(avg(agree),z[k]['same'][0]);compare(avg((idx==H[0].argmax(-1)).all(2)),z[k]['allMatch'][0])
        # Pairwise identity for the population variance of three forecasts.
        m=h-h.mean(-1,keepdims=True)
        var=sum(avg((m[:,:,i]-m[:,:,j])**2)for i,j in [(0,1),(0,2),(1,2)])/9
        compare(var,z[k]['var'])
        if k.startswith(('s0','s8')):
            base=loss['base'+k[1]]
            compare(1-loss[k]/base,z[k]['R'][0]);compare(var/base,z[k]['drift'][0])
    for s in ('0','8'):
        scores=stored['tests'][s]['arms']
        for lab,key in zip(['base','first','rmsResidual','rmsHeads','gateProduct','gateDerivative'],['base'+s]+['s'+s+'m'+i for i in ['0','30','29','15','63']]):
            compare((loss[key]-loss['s'+s+'m31'])/loss['base'+s],scores[lab]['gain'][0])
    print('endpoints, 3-way variance, 12 contrasts verified')
    checkstates(dr,rows)
    geo=jsonread(D/'geometry_seal.json')
    need(geo['time']<jsonread(dr/'index.json')['end']and geo['inputs']==predict(tag),'forecast')
    need(measure(dr,rows,H,geo['inputs'])==jsonread(D/'geometry.json'),'geometry')
    need(field60(dr,rows)==jsonread(D/'field.json'),'field')
    print('ref selection, field verified')
def final():
    files=sorted(v for v in D.rglob('*')if v.is_file()and v!=D/'final.json')+sorted(Path(__file__).parent.glob('p4600_*.py'))
    hashes={v.resolve().relative_to(ROOT).as_posix():sha(v)for v in files}
    if (D/'final.json').exists():need(hashes==jsonread(D/'final.json')['files'],'files')
    else:save(D/'final.json',dict(phase=4600,time=clock(),offline=True,parent=parent,files=hashes))
    print(len(files),sum(p.stat().st_size for p in files),sha(D/'final.json'))
if __name__=='__main__':
    audit(sys.argv[1])
    if sys.argv[-1]=='final':final()
