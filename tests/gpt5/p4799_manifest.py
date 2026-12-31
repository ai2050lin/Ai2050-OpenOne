"""Read-only verify mode includes independent endpoint and cohort recount."""
from p4799_stats import *
def main():
    chk='verify'in sys.argv
    verify(old/'verified.json','weights'in sys.argv)
    for k in ('seal','lock','post','adjust'):verify(R/(k+'.json'))
    for f,h in read(parent/'final.json')['sha256'].items():assert sha(ROOT/f)==h,f
    d=read(R/'test.json');b=checked('base');s=read(R/'stats.json');follow=read(R/'follow.json')
    assert d['model']==describe('glm')
    e,p,i=choose(d,b);assert [e,p,i]==[d[k]for k in ('eligible','pairs','info')]
    hh,uu=analyze(d,b)
    assert {k:v['sel']for k,v in hh.items()}=={k:v['sel']for k,v in d['heads'].items()}and uu['sets']==d['groups36']['sets']
    rows=[json.loads(x)for x in (R/'case_results.jsonl').read_text('utf8').splitlines()]
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'));off=0;meta={}
    for stage,n in [('base',3012),('route',9867),('follow',10202)]:
        arr=checked(stage);assert len(arr)==n
        ck=max(read(R/stage/'audit.json')['checks']);assert ck<.1
        g=collections.defaultdict(dict)
        for j,t in enumerate(arr):
            x=rows[off+j];assert x['trace']==t and x['stage']==stage
            assert tok.decode(t['tokens'],skip_special_tokens=True)==t['text']
            if stage=='base':continue
            r=b[t['seq']];assert x['prompt']==r['prompt']and x['answer']==t['text']
            assert x['held']==(parse(t['text'],t['stop'])[::2]==([r['label']],'single'))
            assert abs(t['margin']-t['score']+(t['rival'][0][1]if t['target']==t['tokens'][0]else t['logit'][0]))<.0001
            if t['arm']=='natural':assert x['exact']and t['tokens']==r['tokens']
            assert t['arm'] not in g[x['case']];g[x['case']][t['arm']]=x
        off+=n;meta[stage]=dict(n=n,cache=ck,limit=sum(t['stop']=='limit'for t in arr))
        if stage=='base':continue
        tr=np.load(R/stage/'trace.npz')
        assert tr['equal']<.0001 and tr['gateErr']<.01 and tr['attention']<.01
        assert np.allclose(tr['nodes36'][:,0]*tr['nodes36'][:,1],tr['nodes36'][:,2],atol=1e-5)
        assert len(g)==188
        if stage=='route':assert groups(g)==s['groups']
        for x in csv.DictReader((atlas/('effects.csv' if stage=='route'else 'follow_effects.csv')).open(encoding='utf-8-sig')):
            k=x['arm'];kk=x.get('base','off')
            a=[(g[c][k]['held'],g[c][kk]['held'])for c in s['groups'][x['panel']]if k in g[c]]
            assert [int(x[y])for y in ('n','lost','saved','newLoss')]==[len(a),sum(not u for u,v in a),sum(u and not v for u,v in a),sum(v and not u for u,v in a)]
    assert len(s['groups']['primary'])==1 and d['need']==44
    spec=read(R/'specificity.json')
    for key in ('all','nonApple'):
        cs=[c for c in s['groups']['matched'] if key=='all' or g[c]['natural']['family']!='apple']
        for label,l,r in [('heads','intactVsd','intactVss'),('B36','addSD','addSS')]+[('B'+str(j),'only'+str(j),'same'+str(j))for j in range(26,36)]:
            x=spec[label+key];assert len(cs)==x['n']
            for arm,k in [(l,'sd'),(r,'ss')]:
                assert sum(g[c][arm]['color']==b[d['info'][c]['sd']]['label']for c in cs)==x[k]
    for c,a in g.items():
        assert abs(a['keep0']['setZ']-a['natural']['z'])<.01
        for k in ('keepOther','keepOtherFlip'):
            i=a[k]['idx'];n,actual,ctrl=tr['norm36'][i]
            assert abs(actual/tr['norm36'][a['keep0']['idx'],1]-1)<.0001
    arr=checked('adjust');assert len(arr)==188*19
    nm=np.load(R/'adjust/trace.npz')['norm36']
    a=collections.defaultdict(dict);maxerr=0.
    for i,t in enumerate(arr):
        r=rows[off+i];assert r['trace']==t and r['stage']=='adjust'
        c=t['case'];k=t['arm'];a[c][k]=r
        assert tok.decode(t['tokens'],skip_special_tokens=True)==t['text']
        assert r['held']==(parse(t['text'],t['stop'])[::2]==([r['label']],'single'))
        if k.startswith('plus'):
            maxerr=max(maxerr,float(abs(nm[i,2]/nm[a[c]['keep0']['idx'],1]-1)))
            assert nm[i,1]<1e-8
        else:assert r['answer']==g[c][k]['answer']
    assert maxerr<1e-4
    off+=len(arr);assert off==len(rows)
    for x in csv.DictReader((atlas/'adjust_effects.csv').open(encoding='utf-8-sig')):
        assert int(x['saved'])==sum(a[c][x['arm']]['held'] and not a[c]['off']['held']for c in s['groups'][x['panel']])
    meta['adjust']=dict(n=len(arr),cache=max(read(R/'adjust/audit.json')['checks']),limit=sum(x['stop']=='limit'for x in arr),maxerr=maxerr)
    obj=dict(id='p4799',status='offline exploratory',scope='GLM-4-9B fruit knowledge',audit=meta,primary=s['primary'],required=d['need'],verifiedIndependently=False,
             result='B36 9884 affects competition. Identity-specific rescue and exclusive upstream path remain unconfirmed.',follow=follow)
    for file in (R/'README.md',atlas/'README.md'):
        for path in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
            if not chk and (file.parent/path).resolve() in (R/'final.json',R/'conclusion.json'):continue
            assert (file.parent/path).is_file(),path
    if chk:assert read(R/'conclusion.json')==obj
    else:assert not(R/'final.json').exists();write(R/'conclusion.json',obj)
    files=sorted(p for p in [*src.glob('p4799*.py'),*atlas.rglob('*'),*R.rglob('*')]if p.is_file()and p!=R/'final.json')
    h=links(files);size=sum(p.stat().st_size for p in files)
    if chk:assert h==read(R/'final.json')['sha256']
    else:write(R/'final.json',dict(sha256=h,time=time.strftime('%F %T'),bytes=size,usage='Local GLM research. Materials, scripts, interventions, errors, generated answers, diagnostic map and paired audit.'))
    print('OK',len(h),round(size/2**20,2),'MiB',off)
if __name__=='__main__':main()
