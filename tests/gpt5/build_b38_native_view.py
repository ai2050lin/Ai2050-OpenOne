"""Build a private offline viewer for the measured B38 channels, using the archived NPZ directly."""
import json
from pathlib import Path
import sys

import numpy as np
from green_source_shape_technical import MDL, file_sha, read
from white_source_shape_field_preflight import lines


HERE=Path(__file__).resolve().parent


def build(work):
    conf=read(MDL/'config.json')
    files={};lookup={}
    for stage in ('pilot','cohort'):
        file=work/(stage+'-native.npz')
        with np.load(file,allow_pickle=False) as z:
            ids=z['ids'].tolist();shifts=z['shift'].tolist()
            assert z['heads'].shape==(len(ids),conf['num_attention_heads']*conf['head_dim'])
            for name in ('g','u','a'):assert z[name].shape==(len(ids),conf['intermediate_size'])
            for i,key in enumerate(zip(ids,shifts)):
                assert key not in lookup;lookup[key]=(stage,i)
        files[stage]=dict(name=file.name,sha=file_sha(file),rows=len(ids))
    cases=[]
    for q in lines(work/'case_results.jsonl'):
        stage,a=lookup[q['ids'][0],q['shift']];stage2,b=lookup[q['ids'][1],q['shift']]
        assert stage==stage2
        cases.append({k:q[k] for k in ('names','prompts','ids','shift','frame','part','measured_first','answer_pos')}|
                     dict(stage=stage,indices=[a,b]))
    payload=dict(cases=cases,files=files,heads=conf['num_attention_heads'],dim=conf['head_dim'],width=conf['intermediate_size'])
    modules=HERE.parents[1]/'frontend/node_modules'
    html=(HERE/'b38_native_field_view.html').read_text(encoding='utf8')
    for package,js,key in [('plotly.js','dist/plotly-gl3d.min.js','PLOT'),('fflate','umd/index.js','ZIP')]:
        html=html.replace('/*'+key+'*/',(modules/package/js).read_text(encoding='utf8')).replace('__'+key+'_LICENSE__',(modules/package/'LICENSE').read_text(encoding='utf8'))
    (work/'b38-native-3d.html').write_text(html.replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/')),encoding='utf8')


if __name__=='__main__':build(Path(sys.argv[1]))
