from p4752_sources import *
R=P/'p4794';old=P/'p4793';atlas=ROOT/'research/gpt5/native_atlas/p4794'
def links(files):
    return {str(p.relative_to(ROOT)):sha(p) for p in files}
def verify(f,model=False):
    for k,h in read(f).items():
        if not model and k.startswith('models'):continue
        assert sha(ROOT/k)==h,k
if __name__=='__main__':
    check_write(R,10<<30);R.mkdir(exist_ok=True);assert not(R/'verified.json').exists()
    print(describe('glm'),flush=True)
    h=read(old/'final.json')['sha256']
    w=MODELS['glm'];files={k:v for k,v in read(old/'verified.json').items()if (ROOT/k).parent==w}
    assert len([k for k in files if k.endswith('safetensors')])==4
    for f in [old/'test.json',old/'panel.json',old/'base/outputs.json',old/'test/outputs.json',old/'base/nodes.npz',old/'verified.json',src/'p4793_run.py']:
        k=str(f.relative_to(ROOT));files[k]=h[k]
    for i,(k,v)in enumerate(files.items()):
        print(time.strftime('%T'),i+1,len(files),k,flush=True);assert sha(ROOT/k)==v
    files.update(links([old/'final.json',ROOT/'tools/power_analysis.py',*[src/(k+'.py')for k in 'research_models p4609_stream p4612_base p4752_sources p4667_run p4787_retry p4787_judge p4787_panel'.split()]]))
    write(R/'verified.json',files)
