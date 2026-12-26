from p4659_base import *
from collections import defaultdict
import re
def prepare():
    check_write(B,8<<30)
    assert not (B/'material.json').exists()
    ts=[Tokenizer.from_file(str(p/'tokenizer.json')) for p in (Q,G)]
    prior=qual['items']+read(O57/'meta.json')['test']+read(O58/'panel.json')
    names={n.casefold() for item in prior for n in item['names']}
    previous={p['group']for p in read(O58/'pairs.json')}
    bins=defaultdict(list)
    files=[code/'p4659_names.txt',Path(__file__),code/'p4659_screen.py',B/'design.md']
    for row in files[0].read_text('utf8').splitlines():
        group,y,*words=row.split()
        assert group not in previous
        for word in words:
            raw=re.match('[a-z_]+',word)[0]
            en,zh=raw.replace('_',' '),word[len(raw):]
            if en in names or zh in names or any(z in zh for z in '红黄绿蓝白黑棕紫灰橙粉'):continue
            if set(colors)&set(en.split()):continue
            names.update([en,zh])
            widths=tuple(len(t.encode(s,add_special_tokens=False).ids)for t in ts for s in [en,zh])
            if max(widths)>6:continue
            key=(group,y,*widths)
            bins[key].append(dict(group=group,gold=colors.index(y),names=[en,zh],bin=str(key)))
    items=[v for batch in bins.values() if len(batch)>1 for v in batch]
    print(len(items),'objects',sum(len(batch)//2 for batch in bins.values()),'possible pairs')
    write(B/'panel.json',items)
    files.append(B/'panel.json')
    for tag,tok in zip(tags,ts):
        rows=[]
        for side in range(2):
            for obj in items:
                for word in ['common','typical']:
                    r=encode(tok,'Sample:\n',obj['names'][side],'\nA '+word+' color is')
                    assert len(r['ids'])==r['end']+5
                    rows.append(r)
                assert np.where(np.array(rows[-2]['ids'])!=rows[-1]['ids'])[0].tolist()==[len(r['ids'])-3]
        print(tag,len(rows),max(len(r['ids'])for r in rows))
        write(B/(tag+'.json'),rows)
        files.append(B/(tag+'.json'))
    write(B/'material.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
if __name__=='__main__':prepare()
