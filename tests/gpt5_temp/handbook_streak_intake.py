"""Find registered streak studies, then inspect published source inventories without running model code."""
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
import json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from mineral_streak_reference import OUT as MSA, REG, read, save, file_sha, Client, checked_dir
OUT=MSA.parent/'handbook_streak_registry_v1'
def history(token):
    checked_dir(OUT,320*2**20,operation='矿物手册大名录条痕、完整外观色域及同组容量')
    cl=Client(token_file=token);hits=[]
    for key,val in [('method','handbook-streak-structural-group.v1'),('method','qwen-mineral-attribute-state.v1'),('q','条痕'),('q','矿粉'),('q','矿物'),('q','结构组')]:
        v=cl.request('/runs?'+urlencode({key:val,'limit':80}));hits.append(dict(term=val,total=v['total'],items=[dict(id=x['id'],title=x.get('title') or x.get('plan',{}).get('title'),reason=x.get('reason')) for x in v['items']]))
    parents={}
    for k,d in [('prior_streak',MSA),('hand',MSA.parent/'real_object_color_shared_units_v1'),('forms',MSA.parent/'mineral_full_answer_v1')]:
        record=read(d/'closeout.json');ack=cl.request('/runs/'+record['run']+'/receipt?verify=true');assert ack['readback_verified'] and ack['receipt_sha256']==record['receipt']
        work=Path(record.get('work',d));files={x['name']:x['sha256'] for x in ack['artifacts']}
        for n in (['facts.jsonl','case_results.jsonl'] if k=='prior_streak' else ['questions.jsonl']):assert files[n]==file_sha(work/n)
        parents[k]=dict(run=record['run'],receipt=record['receipt'],work=work.relative_to(ROOT).as_posix(),files=files)
    assert not any(r['total'] for r in hits[:2]);save(OUT/'history.json',dict(hits=hits,parents=parents,registry=file_sha(REG),new_validation='从结构组名录和另一份出版资料逐种核对真实粉末色与表色，区分单色、可接受集合、文献分歧、共享底本及未见家族。'))
    print([(r['term'],r['total']) for r in hits])
def tree():
    assert (OUT/'history.json').exists()
    url='https://api.github.com/repos/tetherless-world/GEMI/git/trees/master?recursive=1'
    with urlopen(Request(url,headers={'User-Agent':'AI2050 research reference inventory'}),timeout=30) as resp:tree=json.load(resp)
    entries=[(v['path'],v.get('size'),v['sha']) for v in tree['tree'] if v['type']=='blob']
    save(OUT/'gemi-index.json',dict(tree=tree['sha'],url=url,entries=entries))
    print([(p,n) for p,n,_ in entries if p.startswith('data/')][:70])
if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    else:tree()
