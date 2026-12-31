from p4752_sources import *
R=P/'p4791';old=P/'p4790';atlas=ROOT/'research/gpt5/native_atlas/p4791'
if __name__=='__main__':
    check_write(R,10<<30);R.mkdir(exist_ok=True);assert not(R/'verified.json').exists()
    h=read(old/'verified.json')
    for k,v in h.items():assert sha(ROOT/k)==v,k
    for k,v in read(old/'final.json')['sha256'].items():assert sha(ROOT/k)==v,k
    for f in [old/'final.json',old/'panel.json',old/'glm.json',old/'glm/trace.npz',src/'p4790_panel.py',src/'p4790_run.py',src/'p4789_judge.py']:
        h[str(f.relative_to(ROOT))]=sha(f)
    print(describe('glm'),len(h));write(R/'verified.json',h)
