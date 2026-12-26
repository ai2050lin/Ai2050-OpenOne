from p4658_base import *
from collections import defaultdict
import re
novel=set("调味酱 核果坚果 甜食 冰品 金属单质 矿物 无机盐 化学晶体 燃料 气象 动物制品 医疗用品 刃具 运动用品 木制物 弦乐器 光学仪器 轮胎橡胶 道路标志".split())
def prepare():
    check_write(B,12<<30)
    assert not (B/'seal.json').exists()
    prior=read(O57/'meta.json')['test']
    known={s for a in qual['items']+prior for s in a['names']}
    tokenizers=[Tokenizer.from_file(str(p/'tokenizer.json')) for p in (Q,G)]
    bins=defaultdict(list)
    for line in (code/'p4658_names.txt').read_text('utf8').splitlines():
        group,color,*words=line.split()
        for word in words:
            latin=re.match('[a-z_]+',word)[0]
            chinese=word[len(latin):]
            english=latin.replace('_',' ')
            if english in known or chinese in known or any(c in chinese for c in '红黄绿蓝黑白灰粉紫橙棕'):continue
            if english in {'tablet','bicycle tire','stationery','copy paper','rubber tire','pesto','coke','nutmeg','foam','veil','foliage','lead','turf','soccer field','hide','earphones'}:continue
            lengths=tuple(len(t.encode(s,add_special_tokens=False).ids) for t in tokenizers for s in (english,chinese))
            bins[(group,color,lengths)].append(dict(group=group,gold=colors.index(color),names=[english,chinese],novel=group in novel))
    objects=[]
    for key,items in bins.items():
        if len(items)>=2:
            for item in items:
                item['bin']=str(key)
                objects.append(item)
    assert len(set(n for item in objects for n in item['names']))==2*len(objects)
    print('unseen',len(objects),'possible pairs',sum(len(v)//2 for v in bins.values()))
    write(B/'panel.json',objects)
    files=[B/'upstream.json',B/'protocol.md',B/'panel.json',code/'p4658_names.txt',Path(__file__)]
    for tag,tok in zip(tags,tokenizers):
        old=read(O57/(tag+'.json'))[-4*len(prior):]
        rows=[old[2*(j*len(prior)+i)+f] for j in range(2)for i,a in enumerate(prior) if a['panel']=='daily' for f in [0,1]]
        assert len(rows)==376
        for side in range(2):
            for item in objects:
                for word in ['normal','usual']:
                    row=encode(tok,'Subject:'+'\n',item['names'][side],'\nIts '+word+' color is')
                    assert len(row['ids'])==row['end']+5
                    rows.append(row)
                assert np.where(np.array(rows[-2]['ids'])!=rows[-1]['ids'])[0].tolist()==[len(row['ids'])-3]
        for item in range(len(objects)):
            pair=[rows[376+2*(item+j*len(objects))] for j in range(2)]
            assert not set.intersection(*(set(r['ids'][r['start']:r['end']]) for r in pair))
        print(tag,len(rows),max(len(r['ids'])for r in rows))
        write(B/(tag+'.json'),rows)
        files.append(B/(tag+'.json'))
        for stage in [1,2,3]:
            p=O57/(tag[0]+str(stage))
            files.extend([p/k for k in read(p/'done.json')if k in ['components.npz','bases.npz','spec.json','scores.npy','E.npy','name.npy','tail.npy']])
    seal=read(B/'upstream.json')
    for f in files:seal[str(f.relative_to(ROOT))]=sha(f)
    write(B/'seal.json',seal)
if __name__=='__main__':prepare()
