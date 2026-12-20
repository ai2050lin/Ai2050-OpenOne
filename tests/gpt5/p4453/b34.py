"""Post-hoc accounting from P4440 BF16 observations. No model execution or fitted weights."""
import os,sys,traceback,json,csv,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import p4453_readout as parent
import numpy as np
from p4443_restore import BASE,ROOT,need,read,save,freeze,digest,file_sha,Client,check_write

OUT=BASE/'p4453_b34'
PLAN=OUT/'plan.json'
PF=OUT/'preflight.json'
DEST=OUT/'local'
KEY='model.layers.34.mlp.down_proj.weight'
CODE=Path(__file__).resolve()
RULE=('Exploratory follow-up after inspecting P4453 block increments. Audit ONLY the same two pre-existing '
      'pairs (0,6) and (9,17) in all 4 conditions, red ID1151 minus white ID5782. '
      'Use all 51 previously stored B34 down-projection inputs and their original BF16 columns without selecting additional units. '
      'At the same common RMS factor, project the 4-prompt signed input through individual serialized weights; '
      'retain every D x 51 term, total and absolute sum, top absolute cell and channel, and residual vs whole block. '
      'Two associations of the products must agree to 1e-9. Is the contribution aligned with the block and between '
      '0.5 and 1.5 times its size in both examples and both first-form orders? This exploratory cutoff cannot establish '
      'causality or generalized coverage. No subtraction interpreted as model intervention. '
      'CPU offline arithmetic only, no model inference, budget 300s / 256MiB disk.')


def plan():
    src=parent.protocol()
    need(src==read(parent.PLAN) and digest(src)=='55b46d16d950ee8837891eb6ffaea9124edaf28c4ec89d90ab67dd3bd35801f6',
         'P4453 readout plan')
    idx=file_sha(parent.DEST/'index.json')
    need(idx=='7409d2659031a82a3171e9129b650b31ccba0a7f9b36d8e46ee7ee3a7ce78c6e','readout index')
    p={k:src[k] for k in ('schema','kind','domains','family_ids','dataset','acquisition')}
    p.update(title='P4453 B34 已存 51 个单元对红白差的逐参数复算',objective='核对候选列对整块增量的贡献。',
      principle='直接用既存单元值、原始参数和固定末层方向逐元素相乘。',criteria=RULE,
      hypothesis='两个物体对在第一套两种语序下，51 列合计贡献均同向且达到整块一半至一点五倍。',
      alternatives='候选列抵消、贡献反向、其他单元或注意力主导。',analysis=dict(
        method_version='p4453-b34-native-bookkeeping-v1',code_sha256=file_sha(CODE),scoring_sha256=digest(RULE),
        required_artifact_roles=['native_field','case_results'],
        selection=dict(parent=digest(src),readout=idx,scope=parent.SCOPE,runtime=digest(parent.runtime_identity()),
                       units=read(BASE/'p4440/food.plan.json')['analysis']['selection']['units'])))
    need(parent.validate_plan(p)[0]==parent.validate_plan(src)[0],'acquisition')
    return p


def original(q):
    path=parent.MDL
    idx=read(path/'model.safetensors.index.json')['weight_map']
    fn=idx[KEY]
    need(fn=='model-00007-of-00008.safetensors' and file_sha(path/fn)==q['snapshot']['hashes'][fn],'B34 shard')
    with (path/fn).open('rb') as f:
        size=int.from_bytes(f.read(8),'little')
        hdr=json.loads(f.read(size))[KEY]
    start,end=hdr['data_offsets']
    need(hdr['dtype']=='BF16' and hdr['shape']==[5120,17408] and end-start==5120*17408*2,'weight layout')
    w=np.memmap(path/fn,mode='r',dtype='<u2',shape=(5120,17408),offset=8+size+start)
    units=q['design']['units']
    need(len(set(units))==len(units)==51 and units==plan()['analysis']['selection']['units'],'unit ids')
    def decode(a):
        need(a.dtype==np.uint16,'raw inputs')
        x=(a.astype(np.uint32)<<16).view(np.float32)
        need(np.isfinite(x).all(),'finite')
        return x.astype(np.float64)
    mats=[]
    for name in ['pilot','panel']:
        with np.load(parent.SRC/f'{name}_native.npz',allow_pickle=False) as f:
            mats.append(f['b34'])
    z=decode(np.concatenate(mats))
    need(z.shape==(248,51),'inputs')
    return z,decode(w[:,units]),units


def products(z,w,c,mu):
    zz=z[0]-z[1]-z[2]+z[3]
    scalar=c[:,None]*w*(mu*zz)[None,:]
    by_unit=scalar.sum(axis=0)
    direct=(z@w.T)@c
    total=float((direct[0]-direct[1]-direct[2]+direct[3])*mu)
    need(abs(float(by_unit.sum())-total)<1e-9 and
         np.allclose(by_unit,(c@w)*mu*zz,atol=1e-9,rtol=0),'cross check')
    return scalar,by_unit,zz


def calculate(q):
    need(read(parent.DEST/'index.json')['files']==parent.inventory(),'parent inventory')
    z,w,units=original(q)
    rows={p['case_id']:k for k,p in enumerate(q['cases'])}
    reports=read(parent.DEST/'conclusion.json')['conditions']
    with np.load(parent.RAW,allow_pickle=False) as f:
        red,white=f['two_rows'].astype(np.float64)
        c=(red-white)*f['gamma'].astype(np.float64)
    results={}
    full={}
    raw=io.StringIO(newline='')
    writer=csv.writer(raw)
    writer.writerow(['form_order','pair','unit','input_contrast','signed_contribution','absolute_scalar_sum'])
    for k,cond in reports.items():
        form,order=k.split('_')
        for tag,info in cond['examples'].items():
            names=tag.split('_')
            ii=[rows[f'{i}:{form}:{order}:{j}'] for i in names for j in (0,1)]
            matrix,values,x=products(z[ii],w,c,info['common_scale'])
            full[k+'_'+tag]=matrix
            for j,id_ in enumerate(units):
                writer.writerow([k,tag,id_,x[j],values[j],np.abs(matrix[:,j]).sum()])
            block=info['by_boundary'][35]
            value=float(values.sum())
            j=int(np.abs(values).argmax())
            coord,col=map(int,np.unravel_index(np.abs(matrix).argmax(),matrix.shape))
            results[k+'_'+tag]=dict(block=block,total=value,unassigned=block-value,
                ratio=value/block if block else None,aligned_ratio_0p5_to_1p5=0.5<=value/block<=1.5 if block else None,
                abs_units=float(np.abs(values).sum()),abs_all=float(np.abs(matrix).sum()),peak_unit=units[j],
                peak_unit_value=float(values[j]),peak_row=coord,peak_column=units[col],
                peak_scalar_value=float(matrix[coord,col]))
    focus=[v['aligned_ratio_0p5_to_1p5'] for k,v in results.items() if k.startswith('0_')]
    need(len(focus)==4 and len(full)==8,'coverage')
    return dict(conditions=results,criterion=RULE,scope=parent.SCOPE,all_first=all(focus),
                units=units,parameter=KEY,shape=[5120,51]),raw.getvalue().encode('utf-8-sig'),full


def hashes():
    return {p.name:file_sha(p) for p in DEST.iterdir() if p.name!='index.json'}


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['check','local','verify'])
    parser.add_argument('--token-file',type=Path)
    parser.add_argument('--preflight-id')
    args=parser.parse_args()
    check_write(OUT,256*2**20)
    p=plan()
    if args.action=='check':
        OUT.mkdir(exist_ok=True)
        need(not PF.exists(),'existing receipt')
        freeze(PLAN,p)
        pf=Client(token_file=args.token_file).preflight(p)
        save(PF,pf)
        print(pf['preflight_id'],pf['plan_sha256'],len(pf['matches']),len(pf['historical_matches']))
        for m in pf['matches']:
            if set(m['reasons']) & {'same_acquisition_key','same_analysis_key'}:
                print(m['run_id'],m['title'],m['reasons'])
        return
    pf=read(PF)
    need(read(PLAN)==p and digest(p)==pf['plan_sha256'] and
         parent.validate_plan(p)==(pf['acquisition_key'],pf['analysis_key']),'plan mismatch')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('completed','running')
                 for m in pf['matches']),'duplicate')
    q=parent.check_inputs(read(parent.PF)['preflight_id'])
    if args.action=='local':
        need(not DEST.exists() and args.preflight_id==pf['preflight_id'],'prior run or preflight')
        DEST.mkdir()
        idx=dict(start=parent.now(),state='failed',scope=parent.SCOPE,run_id=None,
                 preflight=file_sha(PF),protocol=file_sha(PLAN),code=file_sha(CODE))
        try:
            rep,rows,full=calculate(q)
            save(DEST/'conclusion.json',rep)
            (DEST/'units.csv').write_bytes(rows)
            np.savez_compressed(DEST/'scalars.npz',**full)
            idx.update(state='completed')
        except BaseException:
            idx.update(error=traceback.format_exc())
            raise
        finally:
            idx.update(end=parent.now(),hashes=hashes())
            save(DEST/'index.json',idx)
    else:
        idx=read(DEST/'index.json')
        need(idx['state']=='completed' and idx['hashes']==hashes() and idx['preflight']==file_sha(PF),'index')
        rep,rows,full=calculate(q)
    need(read(DEST/'conclusion.json')==rep and (DEST/'units.csv').read_bytes()==rows,'summary')
    with np.load(DEST/'scalars.npz',allow_pickle=False) as f:
        need(set(f.files)==set(full) and all(np.array_equal(f[k],v) for k,v in full.items()),'scalar data')
    print('verified',len(full),file_sha(DEST/'index.json'))


if __name__=='__main__':main()
