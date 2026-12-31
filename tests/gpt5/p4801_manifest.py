from p4801_results import *
def main():
    chk='verify'in sys.argv
    verify(old/'verified.json','weights'in sys.argv)
    for k in ['seal','lock','supp','retry']:verify(R/(k+'.json'))
    for f,h in read(prior/'final.json')['sha256'].items():assert sha(ROOT/f)==h,f
    d=read(R/'test.json');st=read(R/'stats.json')
    assert d==build()and d['model']==describe('glm')and sets(d)==st['groups']
    rows=[json.loads(y)for y in (R/'case_results.jsonl').read_text('utf8').splitlines()]
    off=0;meta={};a=collections.defaultdict(dict);z=np.load(R/'base/native.npz')['z']
    col=np.array(d['codes']);b=outputs('base')
    for tag in ['base','route','fixed']:
        data=outputs(tag);err=max(read(R/tag/'audit.json')['checks']);assert err<.1
        meta[tag]=dict(n=len(data),cache=err,limit=sum(x['stop']=='limit'for x in data))
        if tag!='base':
            t=np.load(R/tag/'trace.npz');u=t['unit'];assert len(u)==len(data)
            for k in ['attention','gateErr','matchErr','equal']:
                v=float(t[k]);meta[tag][k]=v;assert v<(.0001 if k in ('equal','matchErr')else .01)
            assert abs(u[:,0]*u[:,1]-u[:,2]).max()<.01
        for i,x in enumerate(data):
            y=rows[off+i];assert y['stage']==tag and y['trace']==x
            assert TokenizerCache.decode(x['tokens'],skip_special_tokens=True)==x['text']
            if tag=='base':
                assert d['rows'][i]['prompt']==x['prompt']and TokenizerCache.encode(x['prompt']).ids==d['seq'][i];continue
            c=x['case'];r=d['receivers'][c];k=x['arm'];base=b[r['seq']];a[c][tag,k]=y
            assert y['seq']==r['seq']and y['prompt']==base['prompt']
            assert abs(x['margin']-x['score']+(x['rival'][0][1]if x['target']==x['tokens'][0]else x['logit'][0]))<.0001
            assert abs(np.array(x['colors55']).reshape(11,5)[col==x['target']].item()-x['score'])<.01
            if k in ('natural','replay','replayAll'):assert x['tokens']==base['tokens']
            vs,_,status=parse(x['text'],x['stop']);assert y['held']==(status=='single'and vs==[r['winner']])
            if tag=='route':
                ids=np.array(r['teams']).reshape(-1);assert len(set(ids))==48 and ids[16]==9884
                if k=='natural':assert abs(u[i,2]-z[r['seq'],ids]).max()<.01
                if k in ('dropP','dropI','dropC','dropAll','dropPI','zero'):
                    test=u[i,2].copy()
                    for j,key in enumerate('PIC'):
                        if k=='dropAll'or key in k[4:]:test[j*8:j*8+8]=0
                    if k=='zero':test[16]=0
                    assert np.array_equal(test,u[i,3])
                for letter in 'AB':
                    assert r['rank'+letter]>=3 and base['rival'][0][0]!=b[r[letter]]['tokens'][0]
                    assert y['hit'+letter]==(vs==[r['c'+letter.lower()]]and status=='single')
            elif k[0]in 'PI':
                ids=d['dictionary']['pos'if k[0]=='P'else'neg'][int(k[1:])][:8]
                assert abs(u[i,2,:8]-z[r['seq'],ids]).max()<.01 and not u[i,3,:8].any()
        off+=len(data)
    assert len(rows)==off and len(a)==len(d['receivers'])
    for c,q in a.items():
        assert len(q)==63 and q['route','dropAll']['trace']['tokens']==q['fixed','remove24']['trace']['tokens']
    for key,ii in sets(d).items():
        if not ii:continue
        pane=st['panels'][key]
        assert pane['hit']==sum(a[c]['route',m+m]['hit'+m]for c in ii for m in 'AB')
        assert pane['failed']==sum(not a[c]['route',m+m]['held']for c in ii for m in 'AB')
        for m in 'PI':
            sub=[a[c]['fixed',m+str(j)]for c in ii for j in range(11)if a[c]['fixed',m+str(j)]['priorRank']>=3]
            if key in ('exact','family','new','all','control','legacy'):
                assert sum(x['signed']>0 for x in sub)==read(R/'specificStats.json')[key][m+'3']['expected']
    obj=dict(phase=4801,localOnly=True,model='glm',audit=meta,primary=len(sets(d)['strict']),required=d['need'],exploration=st['panels']['exact'],fixed=read(R/'specificStats.json')['exact'],conclusion='Insufficient independent families. Conditional score support and suppression, not reliable donor-specific recall.',retry='specific/ failed rawA, fixed/ masks absent raw swaps off.')
    for file in (R/'README.md',atlas/'README.md'):
        for path in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
            if not chk and (file.parent/path).resolve() in (R/'final.json',R/'conclusion.json'):continue
            assert (file.parent/path).is_file(),path
    if chk:assert read(R/'conclusion.json')==obj
    else:assert not(R/'final.json').exists();write(R/'conclusion.json',obj)
    files=sorted(p for p in [*src.glob('p4801*.py'),*atlas.rglob('*'),*R.rglob('*')]if p.is_file()and p!=R/'final.json')
    h=links(files);size=sum(p.stat().st_size for p in files)
    if chk:assert h==read(R/'final.json')['sha256']
    else:write(R/'final.json',dict(sha256=h,time=time.strftime('%F %T'),bytes=size,usage='Local GLM research. Materials, scripts, interventions, errors, generated answers, diagnostic map and paired audit.'))
    print('OK',len(h),round(size/2**20,2),'MiB',off)
if __name__=='__main__':main()
