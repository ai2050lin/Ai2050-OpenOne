from p4794_verify import *
from pathlib import Path
R=P/'p4795';atlas=ROOT/'research/gpt5/native_atlas/p4795'
vpath=P/'p4692';neur=P/'p4792'
if __name__=='__main__':
    check_write(R,10<<30);R.mkdir(exist_ok=True);assert not(R/'verified.json').exists()
    h=read(P/'p4794/verified.json')
    files={k:v for k,v in h.items()if k.startswith(('models','tools','tests\\gpt5\\p47','tests\\gpt5\\research','tests\\gpt5\\p46'))}
    for root,kind,paths in [(vpath,'files',['glm_known.json','glm_effect.json','README.md']),(neur,'sha256',['glm.json','panel.json','README.md'])]:
        z={str(Path(k)):v for k,v in read(root/'final.json')[kind].items()}
        for name in paths:
            k=str((root/name).relative_to(ROOT))
            if k in z:files[k]=z[k]
            else:print('not in prior seal',k);files[k]=sha(root/name)
    files.update(links([src/(s+'.py')for s in ('p4794_verify','p4794_natural','p4692_run','p4792_panel','p4793_stats')]))
    for k,v in files.items():
        print(time.strftime('%T'),k,flush=True);assert sha(ROOT/k)==v,k
    assert describe('glm')==read(neur/'glm.json')['model']
    print(describe('glm'))
    write(R/'verified.json',files)
