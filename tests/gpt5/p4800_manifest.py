from p4800_stats import *
def main():
    chk='verify'in sys.argv
    verify(old/'verified.json','weights'in sys.argv)
    verify(R/'seal.json');verify(R/'lock.json')
    for f,h in read(prev/'final.json')['sha256'].items():assert sha(ROOT/f)==h,f
    d=read(R/'test.json');st=read(R/'stats.json')
    assert d['model']==describe('glm')
    b=stage_rows('base');assert all(d[k]==v for k,v in choose(d,b).items())
    assert getsets(d)==st['groups']
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    r=[json.loads(y) for y in (R/'case_results.jsonl').read_text('utf8').splitlines()]
    off=0;meta={};g=collections.defaultdict(dict)
    for tag in ['base','route']:
        arr=stage_rows(tag)
        e=max(read(R/tag/'audit.json')['checks']);assert e<.1
        meta[tag]=dict(n=len(arr),error=e,limit=sum(x['stop']=='limit'for x in arr))
        for i,x in enumerate(arr):
            v=r[off+i];assert v['trace']==x and v['stage']==tag
            assert tok.decode(x['tokens'],skip_special_tokens=True)==x['text']
            if tag=='base':
                assert x['prompt']==d['rows'][i]['prompt'];continue
            c=x['case'];t=d['receivers'][c];k=x['arm'];g[c][k]=v
            assert v['seq']==t['seq'] and v['prompt']==b[t['seq']]['prompt']
            assert abs(x['margin']-x['score']+(x['rival'][0][1]if x['target']==x['tokens'][0]else x['logit'][0]))<.0001
            if k in ('natural','replay','restoreA','restoreB'):assert x['tokens']==b[t['seq']]['tokens']
            col,_,status=parse(x['text'],x['stop'])
            assert v['held']==(col==[t['color']]and status=='single')
            for j,m in enumerate('AB'):
                assert v['hit'+m]==(col==[t['target'+m]]and status=='single')
                assert x['duo'][j]==b[t[m]]['tokens'][0]
        off+=len(arr)
    verify(R/'post.json')
    rr=stage_rows('relay');review=read(R/'review.json');u34=np.load(R/'relay/trace.npz')
    assert review['changed']==0 and review['margin']<.01 and review['amp']<.0001
    meta['relay']=dict(n=len(rr),limit=sum(x['stop']=='limit'for x in rr),error=max(read(R/'relay/audit.json')['checks']))
    nfo=read(R/'relay/teams.json');assert nfo['hash']==sha(R/'relay/nomination.npz')
    f=np.load(R/'relay/nomination.npz');rank=abs(f['coeff'])*f['scale']
    assert list(np.argsort(-rank[0])[:8])==nfo['gate']
    assert [i for i in np.argsort(-rank[1])if i not in nfo['gate']][:8]==nfo['up']
    assert nfo['train']==st['groups']['legacy']
    q=collections.defaultdict(dict)
    for j,x in enumerate(rr):
        y=r[off+j];assert y['trace']==x and y['stage']=='relay'
        assert tok.decode(x['tokens'],skip_special_tokens=True)==x['text']
        c,k=x['case'],x['arm'];q[c][k]=y
        assert y['held']==(parse(x['text'],x['stop'])[::2]==([b[x['seq']]['label']],'single'))
        if k in g[c]:assert g[c][k]['answer']==x['text']
    for x in csv.DictReader((atlas/'mediation.csv').open(encoding='utf-8-sig')):
        idx=st['groups'][x['panel']];k=x['arm']
        obs=[(q[c][s*2],q[c][k+s if k!='original'else s*2],q[c]['natural'])for c in idx for s in 'AB']
        assert int(x['saved'])==sum(not a['held']and z['held']for a,z,n in obs)
        assert int(x['newLoss'])==sum(a['held']and not z['held']for a,z,n in obs)
        assert abs(float(x['z'])-avg([abs(z['setZ']-n['z'])for a,z,n in obs]))<1e-6
    off+=len(rr);assert off==len(r)
    for c,v in g.items():
        t=d['receivers'][c];assert len({t['color'],t['targetA'],t['targetB']})==3
        assert t['opposite'] not in (t['targetA'],t['targetB'])
        assert len({b[t[k]]['family']for k in ['seq','A','B','S']})==4
        if t['exact']:assert all(d['spans'][t[k]]==d['spans'][t['seq']] for k in 'ABS')
    for y in csv.DictReader((atlas/'competition.csv').open(encoding='utf-8-sig')):
        q=comparison(g,st['groups'][y['panel']],y['L'],y['R'])
        assert all(str(v if v!=None else '')==y[k]for k,v in q.items())
    for y in csv.DictReader((atlas/'recovery.csv').open(encoding='utf-8-sig')):
        q=rescue(g,st['groups'][y['panel']],y['base'].split('/'),y['arm'].split('/'))
        assert all(str(v)==y[k]for k,v in q.items())
    tr=np.load(R/'route/trace.npz');u=tr['unit'];end=tr['end']
    total=tr['entry'].astype(float)
    for j in range(26,37):
        total+=tr['att'+str(j)]
        if j<36:total+=tr['mlp'+str(j)]
    assert abs(total/np.sqrt(end[:,2:]+1.5625e-7)-u[:,[0,2]]).max()<.01
    assert abs(u[:,1]*u[:,2]-u[:,3]).max()<.01 and max(st['checks'].values())<.01
    assert max(st['checks'][k]for k in ('equal','control9884'))<.0001
    for x in csv.DictReader((atlas/'rival_counts.csv').open(encoding='utf-8-sig')):
        if x['path']!='both':continue
        cases=[g[c][key] for c in st['groups'][x['panel']] for key in ('AA','BB')]
        failures=[y for y in cases if not y['held']]
        assert len(failures)==int(x['wrong'])
        assert sum(y['trace']['tokens'][0]==b[y['seq']]['rival'][0][0]for y in failures)==int(x['second'])
        assert sum(y['hit'+y['arm'][0]]for y in failures)==int(x['follow'])
    obj=dict(id='p4800',model='glm',status='offline exploratory',audit=meta,checks=st['checks'],primary=dict(st['primary'],p=None)if not st['groups']['primary']else st['primary'],need=d['need'],independentReplication=False,verdict='No independent confirmation of a dedicated identity-to-colour pathway.')
    for file in (R/'README.md',atlas/'README.md'):
        for path in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
            if not chk and (file.parent/path).resolve() in (R/'final.json',R/'conclusion.json'):continue
            assert (file.parent/path).is_file(),path
    if chk:assert read(R/'conclusion.json')==obj
    else:assert not(R/'final.json').exists();write(R/'conclusion.json',obj)
    files=sorted(p for p in [*src.glob('p4800*.py'),*atlas.rglob('*'),*R.rglob('*')]if p.is_file()and p!=R/'final.json')
    h=links(files);size=sum(p.stat().st_size for p in files)
    if chk:assert h==read(R/'final.json')['sha256']
    else:write(R/'final.json',dict(sha256=h,time=time.strftime('%F %T'),bytes=size,usage='Local GLM research. Materials, scripts, interventions, errors, generated answers, diagnostic map and paired audit.'))
    print('OK',len(h),round(size/2**20,2),'MiB',off)
if __name__=='__main__':main()
