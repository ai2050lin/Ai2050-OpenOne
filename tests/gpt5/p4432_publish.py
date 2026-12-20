"""Render the audited reports and the labelled local preview. No new scores or fits."""
import json,base64
import numpy as np
from p4432_design import D,check_write,read,file_sha
def publish():
    check_write(D,32*2**20)
    runs=read(D/'runs.json')
    src={r['tag']:D.parent/r['folder'] for r in runs}
    data={}
    for m in ['q14','gem','glm']:
        a=data[m]={}
        a['sources']={r['tag']:r['folder'] for r in runs if r['tag'].startswith(m) and not r.get('excluded')}
        for stage in ['cal','plain','note','address']+(['chain'] if m=='q14' else ['focus','tag'] if m=='gem' else []):
            tag=m+'_'+stage+('2' if stage=='chain' else '1')
            r=a[stage]=read(src[tag]/'conclusion.json')
            assert r['anchor_pass']
            if stage in ('cal','plain'):
                assert r['frozen']==a['cal']['frozen']
            if stage=='chain':
                a['local']=next(r for r in runs if r['tag']==tag)['archive_state']=='pending_upload'
            if stage in ('note','plain') or (stage=='chain' and not a['local']):
                post=a[stage+'Review']=read(src[m+'-'+stage]/'conclusion.json')
                assert post['flower']['family']=='d12c0v0' and post['flower']['init']=='绿黄黑'
                for split in ['confirm','lock']:
                    met=r['metrics'][split]
                    for k,t in post[split].items():
                        assert met['n']*2==t['n']
                        if stage=='plain':assert met['order']==t['six']
                        else:
                            assert met['table'][k]['joint' if stage=='note' else 'count']==t['six']
                            assert 0<=t['valid_permutation']+t['all_same']+t['order_with_ties']<=t['n']
        assert a['note']['heads']==[a['cal']['frozen'][key] for key in ['step_head','copy_head']]
        if m=='q14':
            a['paired']=read(src['q14-specificity']/'conclusion.json')
            for s in ('disc','confirm','lock'):
                assert a['paired'][s]['n']==a['address']['metrics'][s]['eligible']
                for k,v in a['paired'][s]['table'].items():
                    assert v['j9']==a['address']['metrics'][s]['table'][k]['passed']
        if m=='gem':
            a['measure']=read(src['gem-measure']/'conclusion.json')
            assert file_sha(src['gem_focus1']/'prototype.npz')==file_sha(src['gem_tag1']/'prototype.npz')
            for key in ('focus','tag'):
                assert a[key]['selectors']==a['address']['selectors']
                assert file_sha(src[m+'_'+key+'1']/'selection.npz')==file_sha(src[m+'_address1']/'selection.npz')
                for s in ('confirm','lock'):
                    assert a['measure'][s][key]['joint']==a[key]['metrics'][s]['table']['auto_tag']['count']
        with np.load(src[m+'-plain']/'map.npz') as arr:
            a['maps']={s+str(i):arr[s+str(i)].tolist() for i in range(3) for s in ['confirm','lock']}
    a=data['q14']
    assert a['chain']['head']==a['note']['heads'][0]
    with np.load(src['q14_chain2']/'query.npz') as arr:
        fields={}
        assert int(arr['anchor_group'])==12*24
        values=arr['fields']
        for kind in ['base','sham','compose']:
            # Exact BF16 display conversion only. No registration-dependent secondary analysis.
            x=(values[:,a['chain']['arms'].index(kind)][:,[2,3],:].astype('<u4')<<16).view('<f4')
            assert x.shape==(40,2,5120) and np.isfinite(x).all()
            fields[kind]=[base64.b64encode(x[:,j].copy().tobytes()).decode() for j in range(2)]
    path=D/'atlas-data.js'
    with path.open('w',encoding='utf8') as f:
        for key,obj in [('DATA',data),('FIELDS',fields)]:
            print('window.'+key+'='+json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';',file=f)
    print('linked',len(src),'records',path.name,path.stat().st_size,file_sha(path))
if __name__=='__main__':publish()
