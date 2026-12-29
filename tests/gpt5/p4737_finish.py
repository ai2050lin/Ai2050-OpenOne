"""Consolidated local deliverables and verification hashes."""
from p4737_forecast import *
import json
def finish():
    check_write(R,1<<28)
    rec=dict(phase=4737,time=time.strftime('%F %T'),archive='offline, local only',run='p4737_run.py serial / p4737_matched.py serial (sealed panels only)',rescore='p4737_score.py, p4737_audit.py, p4737_extra.py, p4737_plot.py, p4737_finish.py',models={})
    A=['### 冻结主判','', '括号为校正99.5833%区间，下界为正才通过。','',
       '|模型|Up 误差 S−P|颜色误差 P−S|后五块净缓冲 G−C|置零救援误差 原策略−风险策略|','|---|---|---|---|---|']
    B=['### 真实与等能量交互','', '分母为两主效应的平方能量之和。响应均在十一色去均值分数向量上计算。','',
       '|模型/组|题|候选中/首项中|全量交互 %|等长交互 %|反向等长交互 %|沿轴能量 %|沿轴降Up误差 %|沿轴/等长/全余项降颜色误差 %|','|---|---:|---|---:|---:|---:|---:|---:|---|']
    C=['### 临界预测与回填','', '跳过为风险最高25%的行数。按干预后全词表首项是否回到自然首项算救回，原未变却改变算新增。','',
       '|模型/组|临界/跳过|置零 E|仅 z|固定 J|联合|随机同覆盖|风险策略|风险策略救回/新增|十一色第一/竞争者改变|','|---|---|---:|---:|---:|---:|---:|---:|---|---|']
    D=['### 群体响应','', 'PR 上目标单元 T、同群其余31 G、两者 TG、活跃对照31 C。列出原强度。净缓冲率=1−自由位移能量/钳制后五个 MLP 时的位移能量。','',
       '|模型/群|写入 RMS|自由|后五块钳制|缓冲率 %|逐题缓冲数|','|---|---:|---:|---:|---:|---:|']
    F=['### 探索性补测','', '逐题按较小长度配平 G、C、随机方向。主表为正反向平均，括号为按物重抽95%描述区间。','',
       '|模型|同群净缓冲|对照净缓冲|随机净缓冲|同群减对照|','|---|---|---|---|---|']
    def ci(y):return f'{y[0]:+.6g} [{y[1]:+.6g}, {y[2]:+.6g}]'
    parts=[]
    for tag in MODELS:
        v=read(R/f'{tag}_results.json');audit=read(R/f'{tag}_audit.json');m=read(R/f'{tag}_matched.json')
        rec['models'][tag]=dict(primary=v['primary'],passes=[k for k,h in v['primary'].items()if h[1]>0],control=m['GvsC'],verify=max([*audit['error'].values(),*m['audit'].values(),*v['checks'].values()]))
        A.append('|'+tag+'|'+'|'.join(ci(x)for x in v['primary'].values())+'|')
        for key,h in v['sets'].items():
            a=h['arms'];b=a['safe']
            B.append(f"|{tag}/{key}|{h['n']}|{h['correct']}/{h['first']}|"+'|'.join(f"{100*h[k]['fraction']:.5f}"for k in ['real','equal','negative'])+f"|{100*h['energy']:.4f}|{100*a['P']['upGain']:.2f}|"+'/'.join(f"{100*a[k]['gain']:.2f}" for k in ['P','S','R'])+'|')
            C.append(f"|{tag}/{key}|{h['near']}/{h['skip']}|"+'|'.join(f"{a[k]['E']:.6g}"for k in ['zero','z14','fixed','raw','random','safe'])+f"|{b['saved']}/{b['hurt']}|{b['winner']}/{b['runner']}|")
        for k,h in v['sets']['all']['group'].items():
            D.append(f"|{tag}/{k}|{audit['group'][k]['rms']:.5f}|{h['free']:.7f}|{h['lock']:.7f}|{100*h['ratio']:+.2f}|{h['benefit']}|")
        F.append('|'+tag+'|'+'|'.join(ci(h['net'])for h in m['all'].values())+'|'+ci(m['GvsC'])+'|')
        paths=[R/f'{tag}_{k}.jsonl'for k in ['cases','combined']]
        parts+=paths
    case=R/'case_results.jsonl'
    if not case.exists():
        data=b''.join(p.read_bytes()for p in parts[1::2]);case.write_bytes(data)
    else:
        data=case.read_bytes()
        if all(p.exists()for p in parts[1::2]):assert data==b''.join(p.read_bytes()for p in parts[1::2])
    assert len(data.splitlines())==1740
    for i,line in enumerate(data.splitlines()):
        q=json.loads(line);assert q['row']==i%580 and q['model']==list(MODELS)[i//580]and len(q['matched'])==13 and len(q['result'])==55
    for p in parts:
        if p.exists() and p.resolve()==ROOT.resolve()/'tests/gpt5/result/p4737'/p.name:p.unlink()
    write(R/'conclusion.json',rec)
    (R/'tables.md').write_text('\n'.join(A+['']+B+['']+C+['']+D+['']+F)+'\n','utf8')
    files=[p for p in R.rglob('*')if p.is_file()and p.name!='final.json']+list(src.glob('p4737*.*'))
    write(R/'final.json',dict(sha256={str(f.relative_to(ROOT)):sha(f)for f in files}))
    print(len(files),'files')
if __name__=='__main__':finish()
