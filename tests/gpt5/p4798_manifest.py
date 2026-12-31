from p4798_stats import *
from p4798_merge import audit
def main():
    chk='verify'in sys.argv
    verify(old/'verified.json','weights'in sys.argv)
    for f in ('seal','retry','lock','rerun','boost','equal'):verify(R/(f+'.json'))
    for f,h in read(previous/'final.json')['sha256'].items():assert sha(ROOT/f)==h,f
    d=read(R/'test.json');st=read(R/'stats.json');rep=read(R/'replication.json')
    assert teams()['groups']==d['groups']
    base=verified('base');assert dict(groupids(d,base))==st['groups']
    rows=[json.loads(x)for x in (R/'case_results.jsonl').read_text('utf8').splitlines()]
    off=0;g=collections.defaultdict(dict);auditdata={}
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    for stage,n in [('base',2174),('fixed',6880),('extra',896),('equal',1204)]:
        arr=verified(stage);assert len(arr)==n
        ck=max(read(R/stage/'audit.json')['checks']);assert ck<.1
        for j,t in enumerate(arr):
            x=rows[off+j];assert x['trace']==t and x['stage']==stage
            assert tok.decode(t['tokens'])==t['text']
            if stage!='fixed':continue
            r=base[t['seq']];assert x['prompt']==r['prompt']and x['answer']==t['text']
            assert x['held']==(parse(t['text'],t['stop'])[::2]==([r['label']],'single'))
            assert abs(t['margin']-t['score']+(t['rival'][0][1]if t['target']==t['tokens'][0]else t['logit'][0]))<.0001
            if t['arm']=='natural':assert x['exact']and t['tokens']==r['tokens']
            g[t['case']][t['arm']]=x
        off+=n;auditdata[stage]=dict(n=n,cache=ck,limit=sum(t['stop']=='limit'for t in arr))
    assert len(rows)==off and len(g)==172 and all(len(u)==40 for u in g.values())
    for scope,pairs in st['groups'].items():
        idx=[j*2+k for j in pairs for k in [0,1]]
        for k,q in st['summary'][scope]['arms'].items():
            assert sum(g[i][k]['held']for i in idx)==q['held']
            assert sum(g[2*j][k]['held']and g[2*j+1][k]['held']for j in pairs)==q['both']
        for k,q in st['summary'][scope]['recovery'].items():
            x,y=k.split('_')
            assert [i for i in idx if not g[i][x]['held'] and g[i][y]['held']]==q['saved']
            assert [i for i in idx if g[i][x]['held'] and not g[i][y]['held']]==q['lost']
    assert max(st['errors'].values())<.01 and st['errors']['equal']<.0001
    assert all(abs(x['matched15']['change']-x['matched6']['change'])<1e-4 for x in g.values())
    for name,n in dict(baseline=2174,supplement=896,answers=6880,units=32,nodes=82560,heads=344,replication=rep['pooled']['n'],magnitudes=66,matched=1204).items():
        with (atlas/(name+'.csv')).open(encoding='utf-8-sig',newline='')as f:assert len(list(csv.DictReader(f)))==n
    # Recompute all four statistics from raw, compare without rewriting sealed tables.
    import p4798_merge as m
    m.table=lambda *args:None
    m.write=lambda *args:None
    assert rep==json.loads(json.dumps(audit()))
    import p4798_contrast as cc
    assert cc.main()==read(R/'contrast.json')
    obj=dict(phase=4798,remote=False,model=d['model'],audit=auditdata,stats=st,replication=rep,matched=read(R/'contrast.json'),claim='Exploratory only. H15 vs H6 sign criterion unconfirmed. Native part response does not establish specific color storage.',recheck='p4798_manifest.py verify weights')
    print('Verified',auditdata)
    for file in (R/'README.md',atlas/'README.md'):
        for path in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
            if not chk and (file.parent/path).resolve() in (R/'final.json',R/'conclusion.json'):continue
            assert (file.parent/path).is_file(),path
    if chk:assert read(R/'conclusion.json')==obj
    else:assert not(R/'final.json').exists();write(R/'conclusion.json',obj)
    files=sorted(p for p in [*src.glob('p4798*.py'),*atlas.rglob('*'),*R.rglob('*')]if p.is_file()and p!=R/'final.json')
    h=links(files);size=sum(p.stat().st_size for p in files)
    if chk:assert h==read(R/'final.json')['sha256']
    else:write(R/'final.json',dict(sha256=h,time=time.strftime('%F %T'),bytes=size,usage='Local GLM research. Materials, scripts, interventions, errors, generated answers, diagnostic map and paired audit.'))
    print('OK',len(h),round(size/2**20,2),'MiB',off)
if __name__=='__main__':main()
