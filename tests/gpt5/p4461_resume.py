"""Resume P4461 exactly at hs33 after the first attempt overwrote its wall-clock origin."""
import p4461_run as c
from p4461_run import (np,Path,r,src,read,save,need,file_sha,digest,check_write,cap,host,parent,os,traceback,
  f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,FRAME,NINE,HERE,t,m,g,a,LAYERS,ARMS)
ROOT=c.ROOT/'resume'
D=ROOT/'local'
PLAN=ROOT/'plan.json'
PF=ROOT/'preflight.json'
REF='3ceef3409e3fc5e7d16ac001ef47370663fab99c0fe7dfe5507701f9cb3acec1'
RULE=c.RULE+(' Original timer overwritten by row offset at hs33; attempted 139s. Resume at exact saved hs33, '
 'using remaining 2300s. Keep scoring and cohorts frozen. Match interrupted three hs34 arrays exactly. '
 'Replay all natural positions hs0..31 in prior job, hs32 final only, hs33 entire prefix, hs34..40 in resume.')

def design():
    p,q,sel=c.design()
    stopped=read(c.D/'index.json')
    need(file_sha(c.D/'index.json')==REF and stopped['state']=='failed' and
        "TimeoutError: budget" in stopped['error'] and read(c.PLAN)==p,'interruption')
    need(read(c.D/'selection.json')==sel and read(c.D/'questions.json')==q,'frozen')
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__),HERE/'p4461_resume_cuda.py']:
        scripts[path.name]=file_sha(path)
    p['title']+='（hs33 原样续跑）'
    p['criteria']=RULE
    p['analysis'].update(method_version='p4461-resume-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE))
    p['analysis']['selection'].update(scripts=scripts,stopped=REF)
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name])
    p['acquisition']['capture'].update(layers=list(range(33,41)),restart=REF)
    validate_plan(p)
    return p,q,sel

def verify_data():
    c.verify_data()
    host.reviewed(read(c.PLAN),c.ROOT,read(c.PF)['preflight_id'])
    need(src.inventory(c.D)==read(c.D/'index.json')['files'],'checkpoint')
    offset=0
    for name,path,n in PANELS:
        with np.load(path/'states_32.npz') as f:
            data=f['states']
        for i in [32,33]:
            with np.load(c.D/f'base_{i}.npz') as f:
                need(np.array_equal(f['state'][offset:offset+n],data[i-32,:,-1]),'hs32/33 final')
        offset+=n

def evaluate(q,sel,first):
    import p4461_score as score
    for code in ['base','P20','N20']:
        name=code+'_34.npz'
        with np.load(c.D/name) as v,np.load(D/name) as w:
            need(v.files==w.files and all(np.array_equal(v[k],w[k]) for k in v.files),'replayed '+name)
    old=score.D
    try:
        score.D=D
        host.write(D,*score.score(q,sel),first=first)
    finally:score.D=old

def main(args):
    import p4461_resume_cuda as gpu
    check_write(ROOT,6*2**30)
    p,q,sel=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    verify_data()
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            os.environ['AI2050_TEST_WORK_DIR']=str(D)
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'questions.json',q)
                save(D/'selection.json',sel)
                gpu.run(q,sel)
                evaluate(q,sel,True)
                need(design()[0]==p,'drift')
                idx['state']='completed'
            except BaseException:
                idx.update(error=traceback.format_exc())
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(D))
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'artifacts')
    if args.action=='verify':evaluate(q,sel,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
