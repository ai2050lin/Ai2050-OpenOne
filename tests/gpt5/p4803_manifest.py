"""Local evidence consistency and output checks. No network."""
from p4803_stats import *
from safetensors import safe_open
import torch
def tab(name):return list(csv.DictReader((atlas/(name+'.csv')).open(encoding='utf-8-sig')))
def main():
    chk='verify'in sys.argv
    verify(old/'verified.json','weights'in sys.argv)
    for t in ['seal','lock']:verify(R/(t+'.json'))
    for p,h in read(prev82/'final.json')['sha256'].items():assert sha(ROOT/p)==h,p
    b=data('base');d=read(R/'test.json');assert select()==d and d['model']==describe('glm')
    stats=read(R/'stats.json');gs=groups(d,b);assert gs==stats['groups']
    assert max(stats['sourceError'])<.01 
    assert all(d[k]==x for k,x in discover().items())
    for r in d['receivers']:
        for k,l in [('fact','peer'),('zh','zhPeer'),('seq','cross'),('seq','same')]:
            if r[l]>=0:
                assert r[k]>=0 and b[r[k]]['tokens'][0]==b[r[l]]['tokens'][0]
    off=0;a=collections.defaultdict(dict);meta={}
    t=np.load(R/'trial/trace.npz');u=t['unit'];extra=t['increment'];natural=np.load(R/'base/native.npz')
    ids=d['units'];ctrl=d['controls'];assert len(set(ids+ctrl))==192
    clean={k:natural[k][:,ids]for k in ['gate','up','z']}
    path=MODELS['glm'];key='model.layers.36.mlp.down_proj.weight';shard=read(path/'model.safetensors.index.json')['weight_map'][key]
    with safe_open(path/shard,framework='pt',device='cpu') as f:w=f.get_tensor(key)[:,ids+ctrl].float().T.numpy().astype(float)
    masks=dict(value=slice(0,32),within=slice(32,64),template=slice(64,96),core=slice(0,64),all=slice(0,96))
    targets=dict(ctrlV='value',ctrlI='within',ctrlF='template',ctrlCore='core',ctrlAll='all')
    eq=0.;rep=0.;diff=0.
    with (R/'case_results.jsonl').open(encoding='utf8') as file:
        for tag in ('base','trial'):
            vv=data(tag);e=max(read(R/tag/'audit.json')['checks']);assert e<.1
            meta[tag]=dict(n=len(vv),cache=e,limit=sum(x['stop']=='limit'for x in vv))
            for j,x in enumerate(vv):
                r=json.loads(next(file));off+=1
                assert r['trace']==x and r['stage']==tag and TokenizerCache.decode(x['tokens'],skip_special_tokens=True)==x['text']
                i=x['seq'];base=b[i]
                assert r['held']==held(x,base)
                if tag=='base':
                    assert TokenizerCache.encode(x['prompt']).ids==d['seq'][i];continue
                k=x['arm'];c=x['case'];a[c][k]=r
                assert r['prompt']==base['prompt']and d['receivers'][c]['seq']==i and r['idx']==j
                if k in ('natural','replay'):
                    assert x['tokens']==base['tokens'],(k,i,x['text'],base['text'])
                    rep=max(rep,abs(x['score']-base['logit'][0]))
                assert abs(x['margin']-x['score']+(x['rival'][0][1]if x['target']==x['tokens'][0]else x['logit'][0]))<.0001
                h=u[j,3,:96].copy()
                if k in masks:h[masks[k]]=0
                source=k.replace('joint','').lower()if k.startswith('joint')else k
                if source in d['receivers'][c]:h[:64]=clean['z'][d['receivers'][c][source],:64]
                if k in ('rescueZ','replay','attZ','mlpZ'):h[:64]=clean['z'][i,:64]
                if k=='rescueV':h[:32]=clean['z'][i,:32]
                if k=='rescueI':h[32:64]=clean['z'][i,32:64]
                if k=='rescueG':h[:64]=clean['gate'][i,:64]*u[j,2,:64]
                if k=='rescueU':h[:64]=clean['up'][i,:64]*u[j,1,:64]
                diff=max(diff,float(np.max(abs(h-u[j,4,:96]))))
                if k in targets:
                    idx=masks[targets[k]]
                    am=np.linalg.norm(u[j,3,idx]@w[idx])
                    eq=max(eq,float(abs(np.linalg.norm(extra[j]@w[96:])-am)/am))
                else:assert not extra[j].any()
        assert not file.read()
    assert max(diff,rep,float(t['gateErr']))<.01 and max(eq,float(t['matchErr']))<.0001,(diff,rep,eq)
    assert len(a)==len(d['receivers'])and len(tab('answers'))==len(u)
    for r in tab('panels'):
        vals=[a[i][r['arm']]for i in gs[r['panel']]if r['arm']in a[i]]
        assert len(vals)==int(r['n'])and sum(not z['held']for z in vals)==int(r['loss'])
        assert sum(z['held']and not a[z['case']][r['ref']]['held']for z in vals)==int(r['saved'])
    for r in tab('paired'):
        x,y=r['test'].split('-')
        ix=[a[i]for i in gs[r['panel']]if x in a[i]and y in a[i]and(r['sample']=='all'or not a[i]['both'if x.startswith(('joint','rescue'))else 'core']['held'])]
        assert len(ix)==int(r['n'])
        assert sum(t[x]['held']and not t[y]['held']for t in ix)==int(r['plus'])
        assert sum(t[y]['held']and not t[x]['held']for t in ix)==int(r['minus'])
    obj=dict(phase=4803,model='glm',localOnly=True,primary=len(gs['primary']),damaged=sum(not a[i]['core']['held']for i in gs['primary']),needed=d['need'],audit=meta,errors=dict(post=diff,relativeDown=eq,replay=rep),conclusion='Exploratory. Separation in natural activities alone cannot establish a knowledge-specific function. Primary sample below target.')
    for file in (R/'README.md',atlas/'README.md'):
        for path in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
            if not chk and (file.parent/path).resolve() in (R/'final.json',R/'conclusion.json'):continue
            assert (file.parent/path).is_file(),path
    if chk:assert read(R/'conclusion.json')==obj
    else:assert not(R/'final.json').exists();write(R/'conclusion.json',obj)
    files=sorted(p for p in [*src.glob('p4803*.py'),*atlas.rglob('*'),*R.rglob('*')]if p.is_file()and p!=R/'final.json')
    h=links(files);size=sum(p.stat().st_size for p in files)
    if chk:assert h==read(R/'final.json')['sha256']
    else:write(R/'final.json',dict(sha256=h,time=time.strftime('%F %T'),bytes=size,usage='Local GLM research. Materials, scripts, interventions, errors, generated answers, diagnostic map and paired audit.'))
    print('OK',len(h),round(size/2**20,2),'MiB',off)
if __name__=='__main__':main()
