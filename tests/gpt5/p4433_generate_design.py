"""One fixed-format note with actual unconstrained continuation, paired with four token controls and direct response."""
from p4433_transfer_design import *
from deploy.test_archive_client import validate_plan
def material_notes():
    orig,t=material('q14')
    def ids(s):
        x=t.encode(s,add_special_tokens=False).ids
        assert t.decode(x)==s
        return x
    rows=[]
    for i in range(0,len(orig),21):
        for a,b in [(3,12),(6,15)]:
            g=orig[i+a];h=orig[i+b];k=g['pos'][5]+1
            pref=g['ids'][:k]
            desc=t.decode(pref)
            instr='第一步结束后，按'+'、'.join('「'+s+'」' for s in g['names'])+'的顺序连写三个颜色字，不加标点。记录为「'
            q=[orig[i+a+j]['ids'] for j in range(3)]
            q2=[orig[i+b+j]['ids'] for j in range(3)]
            tail=[x[k:] for x in q2]
            assert all(x[:k]==pref for x in q2+q)
            assert ids(desc+instr)==pref+ids(instr)
            for suffix in tail:
                assert t.decode(pref+ids(instr)+ids('红')*3+ids('」。')+suffix)==desc+instr+'红红红」。'+t.decode(suffix)
            rows.append(dict(fid=g['fid'],case_id=g['fid']+h['program'],names=g['names'],cluster=g['cluster'],
              split=g['split'],program=h['program'],init=[C.index(v) for v in g['init']],ids=pref+ids(instr),text=desc+instr,
              step1=q,direct=q2,mid=[orig[i+a+j]['gold'] for j in range(3)],tail=tail,gold=[orig[i+b+j]['gold'] for j in range(3)]))
    cfg=dict(stage='generate',colors=C,answers=[ids(x)[0] for x in C],blank=ids('？')[0],stop=ids('」。'),
             arms=['direct','neutral','generated','forced','stale','truth'],budget='single CUDA, <30min')
    assert len(rows)==512 and len(ids('？'))==1
    return rows,cfg
def freeze_notes(v):
    rows,cfg=material_notes()
    criteria=('Exploratory, same exposed surname clusters as q14_transfer1. No claim of independent confirmation. '
    'Given only initial state and first exchange generate exactly 3 greedy full vocabulary tokens even for malformed notes. '
    'No re-tokenization, no manual correction, ties use lowest id and count separately, no stop on special id. '
    'Compare ST,TS in direct, neutral ???, true, stale, actual generated, and 3 separate four-color forced reads (tie -> unknown). '
    'Report strict 3-token match, format, single-step performance, final strict four-way and free vocabulary top1, J6. '
    'Exploratory success requires >=.80 valid generated notes in discovery, natural first S,T each >=.80 joint, '
    'and J6 gains >=.10 over direct, neutral and stale with positive paired lower bounds on both later splits. '
    '3000 paired cluster resamples. 48 ordinary forward checks for final queries, >=95% argmax agreement and max color drift <=.75 and rel norm error <.03. '
    'Flat full-prefix forward generation. Extra queries and logical input token costs recorded. Oracle is external help only.')
    tag='q14_generate'+v
    assert not (D/(tag+'.plan.json')).exists()
    submit(tag,'p4433_generate.py',MODELS['q14'],rows,cfg,'无约束三词元记录与交换接续',
      '在第二步出现前贪心生成三个词元，照原样接续。外部三问、旧状态、正确状态与等长问号严格区分。',
      '中间记录如果可由模型自己写出且有效，则在两种次序上均应胜过直接、空记录和旧记录。',
      '格式失败、单步错误、提示长度、位置与复制、第二步未被执行。',criteria,
      'Exposed transfer names, discovery/confirm/lock reported separately only for comparability.',
      dict(layers='all',readouts=['note','step1','final'],boundary='BF16 selected final vectors, token ids, scores, top2'),
      [file_sha(Path(__file__)),file_sha(HERE/'p4433_transfer_design.py')])
    path=D/(tag+'.plan.json');p=read(path)
    p['acquisition']['generation'].update(new_tokens=3,method='unconstrained greedy then final single-token scoring')
    validate_plan(p);save(path,p)
if __name__=='__main__':freeze_notes(sys.argv[1])
