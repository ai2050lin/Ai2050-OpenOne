"""Check the sources for selected trios and register the next data-source lookup."""
from pathlib import Path
from urllib.parse import urlencode
import gzip
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from flower_three_colour_capacity import OUT,MAT,Client,read,save,file_sha
from flower_population_panel import REF
from close_flower_name_path import memo

def close(token):
    s=read(OUT/'conclusion.json');ack=read(OUT/'closeout.json')
    assert ack['run']==s['run'] and not ack['missing']
    assert all(file_sha(OUT/f)==sha for f,sha in read(OUT/'readback.json').items())
    panel=read(OUT/'panel.json')
    wanted={q['name']:q for r in panel for q in r['cells']}
    old={c['genus'] for r in read(MAT/'panel.json') for c in r['cells']}
    assert len(panel)==s['disjoint_lower'] and old.isdisjoint(r['genus'] for r in panel)
    assert all(len({q['color'] for q in r['cells']})==3 for r in panel)
    with gzip.open(REF,'rt',encoding='utf8') as inp:
        verified=set()
        for line in inp:
            name,g,split,refs,grade,color=json.loads(line)
            if name in wanted:
                assert grade=='corroborated' and refs==wanted[name]['refs'] and color==wanted[name]['color']
                verified.add(name)
    assert verified==set(wanted)
    next_history=[]
    client=Client(token_file=token)
    for field,key in [('method','bird-body-part-colour-material.v1'),('q','CUB-200'),('q','鸟类'),('q','羽色'),('q','羽毛'),('q','鸟喙'),('q','物体部位'),('q','器官')]:
        data=client.request('/runs?'+urlencode({field:key,'limit':16}))
        next_history.append(dict(query=[field,key],total=data['total'],results=[dict(run=r['id'],title=r.get('title')) for r in data['items']]))
    save(OUT/'next-source-lookup.json',dict(reference='https://www.vision.caltech.edu/datasets/cub_200_2011/',paper='https://authors.library.caltech.edu/records/cvm3y-5hh21',queries=next_history,verified_real_species=len(verified)))
    first=(OUT/'同属三种真实花色-材料核查.md').read_text(encoding='utf8').split('\n',1)[1]
    text=first+f"\n另从原始全量逐物种资料复核 {len(verified)} 个入选名字、各自的全部来源与参照色。三元组内常量预测的最佳准确率为 1/3。这个上界只涉及三色各一个的选样条件。相较以往绿白配对，此处新检验跨颜色、完整独立属以及每种跨库支持同时成立时的数据容量。只计材料，神经元候选没有新增因果证据，原输入、排除表与索引保留。运行 flower_three_colour_capacity.py prepare / collect / archive、close_flower_three_colour_capacity.py。\n\n"
    text+='下一大阶段优先按物种及部位分开检验颜色，先审作者公开的 CUB-200-2011 鸟类标注。整只鸟、头顶、腹部的常见色分开统计。先检查带观察者把握度、可见性和照片标识的记录，再评估能否在同一只鸟的不同部位、同一部位的不同鸟种间构造可靠对照；排除名称自带颜色与留出照片被用于挑选的情况。作者列出 200 类、11,788 张照片，每图可有 312 个属性；这些数量尚未计入研究覆盖。不同属和近缘种作为独立分组，训练照片频率、只猜鸟种、只猜部位和换名均须作为基线。先做材料容量及独立功效，达到行为门后才考虑干预。 [作者数据说明](https://www.vision.caltech.edu/datasets/cub_200_2011/)\n\n'
    text+=f"[逐项材料结果](../../../{OUT.relative_to(ROOT).as_posix()}/同属三种真实花色-材料核查.md) · [系统总结与已知选词路径](../../../tests/gpt5/result/flower_genus_frame_cross_v1/同一批真实植物的六种问法-研究总结.md)\n"
    memo(3154,'三个同属异色物种的跨来源证据与独立材料上界',text,ack)
    print([(x['query'][1],x['total']) for x in next_history],flush=True)

if __name__=='__main__':close(sys.argv[1])
