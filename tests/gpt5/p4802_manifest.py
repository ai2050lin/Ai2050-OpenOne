"""Local evidence consistency and output checks. No network."""
from p4802_stats import *
from safetensors import safe_open
import torch
def tab(name):return list(csv.DictReader((atlas/(name+'.csv')).open(encoding='utf-8-sig')))
def main():
    chk='verify'in sys.argv
    verify(old/'verified.json','weights'in sys.argv)
    for t in ['seal','lock','retry','signed','signed_retry']:verify(R/(t+'.json'))
    for p,h in read(prev81/'final.json')['sha256'].items():assert sha(ROOT/p)==h,p
    b=out('base');d=read(R/'test.json');assert planning()==d and d['model']==describe('glm')
    stats=read(R/'stats.json');gs=section(d,b);assert gs==stats['groups']
    assert max(stats['sourceError'])<.01 and len(d['primary'])<d['need']
    for i,j in d['primary']:
        assert b[i]['tokens'][0]==b[j]['tokens'][0] and abs(margin(b[i])-margin(b[j]))<=1 and abs(len(d['seq'][i])-len(d['seq'][j]))<=4
    off=0;a=collections.defaultdict(dict);meta={}
    t=np.load(R/'trial/trace.npz');u=t['unit'];extra=t['increment'];natural=np.load(R/'base/native.npz')
    ids=d['units'];ctrl=d['controls'];assert len(set(ids+ctrl))==22
    clean={k:natural[k][:,ids]for k in ['gate','up','z']}
    path=MODELS['glm'];key='model.layers.36.mlp.down_proj.weight';shard=read(path/'model.safetensors.index.json')['weight_map'][key]
    with safe_open(path/shard,framework='pt',device='cpu') as f:w=f.get_tensor(key)[:,ids+ctrl].float().T.numpy().astype(float)
    masks=dict(n9562=[0],n12412=[1],n1409=[2],trio=[0,1,2],shared=list(range(3,11)),all=list(range(11)),onlyT=list(range(3,11)),onlyC=[0,1,2])
    targets=dict(ctrl9562='n9562',ctrl12412='n12412',ctrl1409='n1409',ctrlT='trio',ctrlC='shared',ctrlAll='all')
    eq=0.;rep=0.;diff=0.
    with (R/'case_results.jsonl').open(encoding='utf8') as file:
        for tag in ('base','trial'):
            vv=out(tag);e=max(read(R/tag/'audit.json')['checks']);assert e<.1
            meta[tag]=dict(n=len(vv),cache=e,limit=sum(x['stop']=='limit'for x in vv))
            for j,x in enumerate(vv):
                r=json.loads(next(file));off+=1
                assert r['trace']==x and r['stage']==tag and TokenizerCache.decode(x['tokens'],skip_special_tokens=True)==x['text']
                i=x['seq'];base=b[i]
                assert r['held']==correct(x,base['label'])
                if tag=='base':
                    assert TokenizerCache.encode(x['prompt']).ids==d['seq'][i];continue
                k=x['arm'];c=x['case'];a[c][k]=r
                assert r['prompt']==base['prompt']and d['receivers'][c]['seq']==i and r['idx']==j
                if k in ('natural','replay'):
                    assert x['tokens']==base['tokens'],(k,i,x['text'],base['text'])
                    rep=max(rep,abs(x['score']-base['logit'][0]))
                assert abs(x['margin']-x['score']+(x['rival'][0][1]if x['target']==x['tokens'][0]else x['logit'][0]))<.0001
                h=u[j,3,:11].copy()
                if k in masks:h[masks[k]]=0
                if k in ('same','wrong','cross','otherForm'):h=clean['z'][d['receivers'][c][k]]
                if k in ('rescueZ','replay','attZ','mlpZ'):h=clean['z'][i]
                if k in ('onlyT','rescueT'):h[:3]=clean['z'][i,:3]
                if k in ('onlyC','rescueC'):h[3:]=clean['z'][i,3:]
                if k=='rescueG':h=clean['gate'][i]*u[j,2,:11]
                if k=='rescueU':h=clean['up'][i]*u[j,1,:11]
                diff=max(diff,float(np.max(abs(h-u[j,4,:11]))))
                if k in targets:
                    idx=masks[targets[k]]
                    am=np.linalg.norm(u[j,3,idx]@w[idx])
                    eq=max(eq,float(abs(np.linalg.norm(extra[j]@w[11:])-am)/am))
                else:assert not extra[j].any()
        vv=out('dose');inc=np.load(R/'dose/trace.npz')['increment'];sc=read(R/'scale.json')
        e=max(read(R/'dose/audit.json')['checks']);assert e<.1 and len(vv)==7*len(a)
        meta['signed']=dict(n=len(vv),cache=e,limit=sum(x['stop']=='limit'for x in vv))
        for j,x in enumerate(vv):
            y=json.loads(next(file));off+=1;i=x['seq']
            assert y['stage']=='signed'and y['trace']==x and y['held']==correct(x,b[i]['label'])
            assert TokenizerCache.decode(x['tokens'],skip_special_tokens=True)==x['text']
            aim=np.zeros(11);k=x['arm']
            if k=='natural':assert x['tokens']==b[i]['tokens']
            else:
                h=ids.index(int(k.lstrip('plusmine')))
                aim[h]=sc[h]*(1 if k.startswith('plus')else -1)
            assert abs(aim-inc[j]).max()<1e-5
        assert not file.read()
    assert max(diff,rep,float(t['gateErr']))<.01 and max(eq,float(t['matchErr']))<.0001,(diff,rep,eq)
    assert len(a)==len(d['receivers'])and len(tab('answers'))==len(u)
    for r in tab('panels'):
        vals=[a[i][r['arm']]for i in gs[r['panel']]if r['arm']in a[i]]
        assert len(vals)==int(r['N'])and sum(not z['held']for z in vals)==int(r['lost'])
        assert sum(z['held']and not a[z['case']][r['base']]['held']for z in vals)==int(r['saved'])
    obj=dict(phase=4802,model='glm',localOnly=True,matched=len(d['primary']),needed=d['need'],audit=meta,errors=dict(post=diff,relativeDown=eq,replay=rep),paired=stats['paired'],retry='route stopped before output for numeric precision, trial used linear increment.',conclusion='Exploratory. Exact word and confidence pairs below target. No categorical knowledge-specific assignment.')
    for file in (R/'README.md',atlas/'README.md'):
        for path in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
            if not chk and (file.parent/path).resolve() in (R/'final.json',R/'conclusion.json'):continue
            assert (file.parent/path).is_file(),path
    if chk:assert read(R/'conclusion.json')==obj
    else:assert not(R/'final.json').exists();write(R/'conclusion.json',obj)
    files=sorted(p for p in [*src.glob('p4802*.py'),*atlas.rglob('*'),*R.rglob('*')]if p.is_file()and p!=R/'final.json')
    h=links(files);size=sum(p.stat().st_size for p in files)
    if chk:assert h==read(R/'final.json')['sha256']
    else:write(R/'final.json',dict(sha256=h,time=time.strftime('%F %T'),bytes=size,usage='Local GLM research. Materials, scripts, interventions, errors, generated answers, diagnostic map and paired audit.'))
    print('OK',len(h),round(size/2**20,2),'MiB',off)
if __name__=='__main__':main()
