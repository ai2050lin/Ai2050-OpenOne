"""Prepare reproducible local report and verify transfer matrices."""
from p4739_score import *
def finish():
    check_write(R,1<<28)
    info=dict(phase=4739,run='p4739-'+sha(R/'seal.json')[:16],time=time.strftime('%F %T'),status='local_only',git='4cf790797bfc30ef4e8554fbc570b4892d730df6 + local source hashes',
        commands=['p4739_panel.py seal','p4739_run.py serial','p4739_score.py','p4739_decompose.py','p4739_metric.py','p4739_plot.py','p4739_finish.py'],models={})
    t=['### 主判与校正区间','每格为训练均值误差减预测误差，末列为保持双钳误差减回填误差。384 个日常名称，按物重抽。','',
       '|模型|Gate|Up|敏感度 S|直接救援|','|---|---|---|---|---|']
    a=['### 各层提前预测','六项预测以相应训练均值为基准，最后三项用双钳为基准，单位均为平方减误百分比。','',
       '|模型/组/层|Gate|Up|乘积|S|竞争起点 D|输出增量|直接恢复|正则恢复|两支合成恢复|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    b=['### 十一色赢家与翻转','命中指自然首步十一色和全词表首词元。救回/损伤参照 J，非事实正确率。预报列为严格翻转命中/新增翻转误报。','',
       '|模型/组|题/物|命中|双钳改变|hs14 直接|正则|两支|同色换物|输入预报|已知 D|真实 S 和剂量|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    g=['### 来源与下游读取','注意力与 MLP 分别为仅恢复该累计写入时的分支平方减误率。和为两条恢复结果相加。下游列为钳制或固定后相对完整敏感度的有符号投影。','',
       '|模型/组/分支|注意力 %|MLP %|和 %|不参与动态计算的后五块|固定注意力|固定 MLP|真实剂量一阶恢复 %|','|---|---:|---:|---:|---:|---:|---:|---:|']
    e=['### 单个下游块的因果钳制','百分比为固定分支后相对自由响应的投影变化，负值表示移除该响应后减弱。','',
       '|模型|块|注意力|MLP|','|---|---|---:|---:|']
    def fmt(l):return '|'.join(f'{100*x:.3f}' for x in l)
    for tag in MODELS:
        v=read(R/f'{tag}_results.json');d=R/tag
        info['models'][tag]={k:x for k,x in v.items()if k!='sets'}
        t.append('|'+tag+'|'+'|'.join(('✓ ' if ok else '× ')+('%.5g [%.5g, %.5g]'%tuple(u))for u,ok in zip(v['primary'],v['passed']))+'|')
        for name,s in v['sets'].items():
            h=s['arms'];p=s['early']['14']['boundary']
            for k,q in s['early'].items():
                a.append(f'|{tag}/{name}/{k}|'+fmt(q['skill']+[h[r+k]['recovery']for r in ['z','fit','branches']])+'|')
            b.append(f"|{tag}/{name}|{s['n']}/{s['entities']}|{s['ok']}/{s['first']}|{s['changed']}|"+'|'.join([f"{h[k]['saved']}/{h[k]['hurt']}"for k in ['z14','fit14','branches14','wrong']]+[f"{p[k]['strict']}/{p[k]['false']}"for k in ['sealed','atD','full']])+'|')
            for k,q in s['branch'].items():
                g.append(f"|{tag}/{name}/{k}|"+fmt([q['attention'],q['mlp'],q['sum']])+'|'+'|'.join(f"{s['sensitivity'][r]['aligned']:.4f}"for r in ['direct','freezeAtt','freezeMLP'])+f"|{100*s['linearSkill']:.3f}|")
        ss0=list(v['sets']['object']['sensitivity'].items())[4:]
        for i in range(0,10,2):
            e.append(f"|{tag}|{ss0[i][0].split('_')[0]}|"+fmt([x[1]['aligned']-1 for x in ss0[i:i+2]])+'|')
        m=read(R/f'{tag}_metric.json');info['models'][tag]['hs14']=v['sets']['object']['early']['14']['skill']
        info['models'][tag]['rescue']=v['sets']['object']['arms']['z14']
        assert max(v['checks'].values())<.01
    lines=(R/'case_results.jsonl').read_text('utf8').splitlines();assert len(lines)==3072
    for i,r in enumerate(lines):
        x=json.loads(r);assert x['model']==list(MODELS)[i//1024] and x['i']==i%1024 and len(x['arms'])==36
    (R/'tables.md').write_text('\n'.join(t+['']+a+['']+b+['']+g+['']+e)+'\n','utf8')
    info['meaning']='See README.md and tables.md for primary outcomes. Gate and Up prediction, conditional sensitivity prediction, and replay are distinct. Sparse flips are descriptive.'
    write(R/'conclusion.json',info)
    files=[x for x in R.rglob('*')if x.is_file()and x.name!='final.json']+list(src.glob('p4739*.*'))
    write(R/'final.json',dict(sha256={str(x.relative_to(ROOT)):sha(x)for x in files},retain='Local offline. Keep raw panels, masks, serialized early forecasts, scores, slopes, hashes and scripts. Tables and figures reproducible.'))
    for k,h in read(R/'final.json')['sha256'].items():assert sha(ROOT/k)==h
    print(info['run'],len(files),len(lines))
if __name__=='__main__':finish()
