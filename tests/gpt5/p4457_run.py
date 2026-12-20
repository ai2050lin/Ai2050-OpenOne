"""P4457: linked 2^3 interventions, anchored on frozen P4456 native data. No centre registration."""
import traceback,json
import p4456_basis as b
import p4456_birds as bird
from p4456_basis import (Path,BASE,prev,src,read,save,freeze,digest,file_sha,need,check_write,np,cap,
                        parent,margin,rms,color,runtime_identity,validate_plan,f64)
import p4456_run as host
from shared.dist_protocol.mechanism_trace import GpuLease

ROOT=BASE/'p4457'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
HERE=Path(__file__).parent.resolve()
TARGET=9998
PANELS=[('food',b.D,prev.D/'evaluation',640),('birds',bird.D,bird.D/'test',256)]
OLD={'0000':'base','1111':'positive','1101':'restore','0010':'only'}
# Four bits: post-attention residual, other MLP products, target up, target gate.
ARMS=['0000','1111','1101','0010','0001','1110','0011','1100','1000','0111','0100','1011']
NEW=[a for a in ARMS if a not in OLD]
RULE=('Exposed P4456 food evaluation 640 and 256 bird test rows only, discovery without new holdout. '
 'Fixed B33 rank 1..128 from 24 P4455 discovery food names, last position only. '
 'Cross B34 post-attention residual R, 17407 other products O, target U9998 up and SiLU gate G. '
 '0 denotes original, 1 B33 group off. Two cubes: (R=O,U,G) and (R,O,U=G). No freezing subsequent layers. '
 'Reconstruct all four old corners bit for bit with same B33 prefix and BF16 products, six last states, '
 '16 scores, 48 logits. Stop if any drift. Native amplitude, exactly same prefix, no arbitrary vector additions. '
 'Primary quantity M=max white logit minus max other colour. Test full z sufficiency and recovery in each '
 'of 2 frames x 2 panels vs prior up intervention: require RMS change >=.25, residual at most .50 times '
 'RMS change BOTH ways in all cells. Also assess R and O as alternatives by same test. Test equivalent '
 'controlled swaps of the gate alone. A failure limits the claim to this particular intervention. '
 'Report signed projection of mean marginal contributions over all orders in each cube, nonlinear interactions, '
 'raw RMS and unique first-token losses, plus descriptive reference gains for birds. Equal item bootstrap 2000 '
 'draws seed 4457 for intervals of both ratios, independent units are 80 names and 32 species, not prompts. '
 'Check paired RMS of full and partial pathways on frozen 80 matched pairs. '
 'One CUDA Qwen3-14B BF16 SDPA, no KV, batch 8 left pad 64 seed 4440. Disk 4 GiB, free GPU 12 GiB, '
 'RAM and commit 9 GiB, time 1800s. No upload or registration. No weight changes.')

def design():
    need(file_sha(b.D/'index.json')==bird.ORIG and file_sha(bird.D/'index.json')==
         '509c9d7351594993202ad5ad6db862d9dbe08144a40e988c984ca8e929f16a0c','parents')
    need(file_sha(prev.D/'index.json')==b.PARENT,'food source')
    first,second=read(b.D/'questions.json'),read(bird.D/'test/questions.json')
    need(first==b.design()[1] and first['design']==second['design'] and
         first['snapshot']==second['snapshot'] and second['cases']==bird.questions()['cases'][64:],'questions')
    q=dict(first,cases=first['cases']+second['cases'])
    need(len(set(t['case_id'] for t in q['cases']))==896,'ids')
    p=read(b.PLAN)
    files=[Path(__file__).resolve(),HERE/'p4457_cuda.py',HERE/'p4457_score.py',Path(bird.__file__),*b.SCRIPTS]
    scripts={x.name:file_sha(x) for x in files}
    p.update(title='P4457 组干预后 9998 门、上投影、完整乘积及其余路径',
       hypothesis='完整乘积能在两批旧题中复现和救回 B33 组合干预的主要输出分差。',
       objective='区分门、其他 MLP 单元和残差通路。旧题只作发现。',
       principle='相同问题原状态与关组状态的两个完整三因子交叉试验，严格核对已有四臂。',
       alternatives='门的改变、其他单元、注意力后残差或多路相消。',criteria=RULE,
       family_ids=['p4455-food-region-natural-v1','bird-part-colour-cornell-v1'],
       dataset=dict(id='p4457-exposed-food-birds',revision='v1',case_count=896,content_sha256=digest(q),
         questions_file_sha256=digest(q),exposure='All exposed, not a new validation set.',
         split_manifest_sha256=digest([r['case_id'] for r in q['cases']])),
       analysis=dict(method_version='p4457-native-cubes-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
         selection=dict(origins=[file_sha(d/'index.json') for _,d,_,_ in PANELS],
           frozen=file_sha(b.D/'selection.json'),scripts=scripts,arms=ARMS),required_artifact_roles=['native_field','case_results']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),inputs_sha256=digest([r['ids'] for r in q['cases']]),
        questions_file_sha256=digest(q),capture=dict(layers=list(range(33,41)),targets=['B34/U9998'],
        boundary='B34 post attention residual and MLP product, last input position only; B33 original or fixed 128 KO.',
        readouts=['answer'],batch=8,pad=64,arms=ARMS))
    validate_plan(p)
    return p,q

def verify_parents():
    need(src.inventory(b.D)==read(b.D/'index.json')['files'] and bird.inventory()==read(bird.D/'index.json')['files'],'parents inventory')
    need(read(b.D/'selection.json')==read(bird.D/'selected.json')==b.freeze_set()[0],'selection')

def load_data(panel,k):
    _,path,source,_=panel
    folder=(source if path==bird.D else path) if k in OLD else D
    file=OLD.get(k,panel[0]+'_'+k)+'.npz'
    with np.load(folder/file,allow_pickle=False) as f:return {a:f[a] for a in f.files}

def main(args):
    check_write(ROOT,4*2**30)
    plan,q=design()
    if args.action=='check':return host.preflight(plan,ROOT,args.token_file)
    host.reviewed(plan,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    verify_parents()
    import p4457_cuda as engine
    import p4457_score as metrics
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'questions.json',q)
                engine.run(q,read(b.D/'selection.json')['indices']['positive'])
                host.write(D,*metrics.score(q),first=True)
                need(design()[0]==plan,'plan drift')
                idx['state']='completed'
            except BaseException:
                idx['error']=traceback.format_exc()
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(D))
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'files')
    host.write(D,*metrics.score(q),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
