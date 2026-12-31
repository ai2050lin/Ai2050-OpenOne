"""Offline identity verification and reuse of the exact frozen P4788 category intersection."""
from p4752_sources import *
R=P/'p4789';old=P/'p4788'
if __name__=='__main__':
    check_write(R,8<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    hashes={k:h for k,h in read(old/'verified.json').items() if k.startswith('models')}
    for tag,folder in MODELS.items():
        print(describe(tag),flush=True)
        for f in [*folder.glob('*.safetensors'),folder/'tokenizer.json',folder/'config.json']:
            assert str(f.relative_to(ROOT)) in hashes
    for k,h in hashes.items():
        assert sha(ROOT/k)==h,k
        if k.endswith('.safetensors'):print(time.strftime('%T'),k,flush=True)
    for k,h in read(old/'final.json')['sha256'].items():
        assert sha(ROOT/k)==h,k
        if k.endswith(('panel.json','lock.npz','summary.json','run.py','bridge.py','bridge\\qwen.json','bridge\\glm.json','bridge\\llama.json')):hashes[k]=h
    for f in [old/'final.json',ROOT/'tools/power_analysis.py',*[src/(k+'.py')for k in 'p4752_sources p4722_panel p4609_stream p4612_base p4667_run p4787_retry research_models p4788_audit'.split()]]:
        hashes[str(f.relative_to(ROOT))]=sha(f)
    write(R/'verified.json',hashes)
