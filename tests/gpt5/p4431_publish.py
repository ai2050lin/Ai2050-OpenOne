"""Render copies of measured summary fields. Never infer new per-case statistics here."""
import sys,json,base64
from pathlib import Path
import numpy as np
from p4431_design import D,check_write,read,save,file_sha
def summary():
    check_write(D,40*2**20)
    records=read(D/'runs.json')
    source={r['tag']:D.parent/r['folder'] for r in records if not r.get('failed')}
    data={};fields={}
    for tag in ['glm','q4','q14']:
        out=data[tag]={}
        for stage in ['pilot','grid','ops','path','scale']+(['steps'] if tag=='q14' else []):
            k=tag+'_'+stage+('2' if stage=='path' else '1')
            r=read(source[k]/'conclusion.json')
            out[stage]=r
            if stage in ('pilot','grid'):
                out[stage]['metrics']={k:v for k,v in r['metrics'].items() if k=='all' or k.startswith(('lock','frame','split'))}
        grid=source[('glmv2' if tag=='glm' else tag)+'-grid']
        out['review']=read(grid/'conclusion.json')
        out['order']=read(source[tag+'-ops']/'conclusion.json')
        # Historical metadata fix. The exact archived code slices the permuted row
        # indices to train2.sum() but logs their sum rather than their length.
        direct=out['ops']['prediction']['direct']
        direct['archived_index_sum']=direct['n']
        direct['n']=out['ops']['prediction']['bag']['n']
        assert direct['n']==1632
        direct['note']='Row-count erratum only. See unmodified registered script and conclusion.'
        out['protection']=read(source[tag+'-scale']/'conclusion.json')
        out['natural']={name:sum(out[k]['metrics']['all'][name] for k in ('pilot','grid'))
              for name in ['n','base','j4','all6','target_hits','protected_miss','top4joint']}
        out['source']={r['tag']:r['folder'] for r in records if r['tag'].startswith(tag) and not r.get('failed')}
        fields[tag]={}
        with np.load(grid/'map.npz') as fp:
            for name in ['raw','scaled','account']:
                a=fp[name][:,4:6,:].astype('<f4')
                assert np.isfinite(a).all()
                fields[tag][name]=[base64.b64encode(a[:,j,:].copy().tobytes()).decode() for j in range(2)]
                fields[tag]['width']=a.shape[-1]
                fields[tag]['levels']=a.shape[0]
            ids=fp['ids'].tolist()[4:6]
            assert ids==out['review']['anchors'][4:6]
            cases=read(grid/'questions.json')['cases']
            assert all(cases[i]['e']=='玫瑰' and cases[i]['frame']==j and cases[i]['k']==0 for j,i in enumerate(ids))
            fields[tag]['id']=[cases[i]['family_id'] for i in ids]
    save(D/'summary.json',data)
    print('summary',file_sha(D/'summary.json'))
    with (D/'atlas-data.js').open('w',encoding='utf8') as f:
        f.write('window.RESULTS='+json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';\n')
        f.write('window.FIELDS='+json.dumps(fields,separators=(',',':'))+';\n')
    print('atlas',file_sha(D/'atlas-data.js'))
if __name__=='__main__':summary()
