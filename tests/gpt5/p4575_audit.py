"""CPU-only consistency audit. Does not register evidence or modify model weights."""
from p4575_analyze import *
def audit():
    check_write(ROOT75,50*2**20)
    check(OUT/'final.json',BASE74)
    for k,h in jsonread(OUT/'final.json')['files'].items():
        if k.startswith('frontend/'):check(ROOT75/'prior'/k,h)
    for k,h in jsonread(D74/'protocol.json')['inputs'].items():check(ROOT/k,h)
    for run,script in [('position','positions'),('kernel','kernel'),('trajectory','path')]:
        plan=jsonread(AN/(run+'_plan.json'))
        check(Path(__file__).with_name('p4575_'+script+'.py'),plan['script' if run=='position' else 'code'])
    check(AN/'kernel.json',jsonread(AN/'trajectory_plan.json')['source'])
    report=jsonread(AN/'report.json')
    board=jsonread(AT/'board.json')
    need(board['report']==report and report['kernel']==jsonread(AN/'kernel.json'),'board')
    need(sha(AT/'board.json')in(ROOT/'frontend/src/components/v8/colorAtlas/joint.js').read_text(encoding='utf8'),'digest')
    data=np.fromfile(AT/'tiles.bin',dtype='<f4').reshape(1620,778)
    for j,r in enumerate(board['rows']):
        need(r['token']==spans[j] and hashlib.sha256(data[j]).hexdigest()==r['sha'],'row')
        if r['match']:
            other=board['rows'][r['wrong']]
            need(other['id']!=r['id'],'wrong identity')
            def subject(q):return sub[q//4]if q<1336 else cases[q-1336]
            for key in ('genus','gold'):need(subject(j)[key]==subject(r['wrong'])[key],key)
    for mode,tag,pos in [('native','native1',448),('float','float1',613)]:
        site,sc=check75(tag)
        need(np.array_equal(data[:,440:442],site['z']),'z')
        y=center(sc-sc[:,:1])
        need(np.array_equal(y.astype('f4'),data[:,pos:pos+165].reshape(y.shape)),'signed logits')
        for key,idx,fam,n in cohorts():
            group=report[mode][key]
            for u,j in enumerate(('14495','390')):
                slope=(y[idx,11+2*u]-y[idx,12+2*u])*2
                test=-site['z'][idx,u,None]*report['norm'][u]*slope
                obs=y[idx,2+u]
                gain=1-((test-obs)**2).sum()/(obs**2).sum()
                need(abs(gain-group[j]['gain']['pulse'])<2e-6,'slope')
    h=field('state',7,-1)
    need(np.array_equal(pool(h)[:1336],np.load(U/'clock2/local/steps7.npy',mmap_mode='r')[:,1,0]),'hs8')
    for i in range(3):
        rms=np.sqrt(mse(h-field('cut',7,i)))
        need(np.allclose(rms,data[owner,(7*11+loc)*5+2+i]),'cut')
    tr=jsonread(AN/'trajectory.json')
    need(abs(tr[-1]['name'][1]-report['kernel']['interaction']['summed'])<.0001,'kernel')
    need(jsonread(ROOT75/'client/smoke.json')['errors']==[],'browser')
    fs=[p for p in ROOT75.rglob('*')if p.is_file()and p.name!='final.json']+list(Path(__file__).parent.glob('p4575*.*'))
    fs+=list((ROOT/'frontend/src/components/v8/colorAtlas').glob('*.*'))+[ROOT/'frontend/electron/colorAtlas.cjs']
    manifest=dict(phase=4575,prior=BASE74,evidence='local exploratory, no central actions',files={p.relative_to(ROOT).as_posix():sha(p)for p in sorted(fs)})
    dst=ROOT75/'final.json'
    if dst.exists():need(manifest==jsonread(dst),'file drift')
    else:save(dst,manifest)
    print(sha(dst),len(manifest['files']),sum(p.stat().st_size for p in fs))
if __name__=='__main__':audit()
