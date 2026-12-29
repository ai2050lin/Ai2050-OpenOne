"""Assemble self-contained results for local audit."""
from p4738_score import *
def finish():
    check_write(R,1<<28)
    c=dict(phase=4738,run='p4738-'+sha(R/'seal.json')[:16],when=time.strftime('%F %T'),archive='local only',
        source='4cf790797bfc30ef4e8554fbc570b4892d730df6 + working tree, hash manifest',commands=['p4738_panel.py seal','p4738_run.py serial','p4738_score.py','p4738_extra.py','p4738_plot.py','p4738_finish.py'],
        models={},limits='Three native units, forced first-token competition. No new model weights. Early rescue uses recipient NR as baseline.',
        finding='Single-product transfer partial. Direction choice affects dominant term. hs14 predicts small interaction in Qwen only, reduces clamped output error in GLM and Llama only.')
    t=['### 四个主判','每格为基线减候选的平均平方误差与校正99.5833%区间，✓含附加门槛。最后一列是向量误差，其余为标量误差。','',
       '|模型|单项 A 胜零|双项 C 胜 A|hs14 预测 C 胜零|hs14 救援胜保持双钳|','|---|---|---|---|---|']
    a=['### 方向与三格预测','每行前三项及错配为交互平方减误率%，正值优于零。末列为联合格单元回填对十一色误差相对加法的降幅%。','',
       '|模型/集/轴|行|A|B|C|错配 C|轴能量占比 %|交互 RMS|C 输出减误 %|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    b=['### 浅层预测与救援','前两项为联合格的分支增量相对训练边差均值之和的减误率。C 相对交互猜零。救援从双钳出发，恢复和损伤按十一色赢家对未钳联合格。','',
       '|模型/集/层|门 %|Up %|C %|救援 %|恢复/损伤|','|---|---:|---:|---:|---:|---|']
    g=['### 因果钳制','E 为去均值十一色对联合格的平均平方距离。交互降幅按相同钳制下的四格输出二重差。','',
       '|模型/组|E|十一色改变|全词表改变|交互能量降幅 %|','|---|---:|---:|---:|---:|']
    def fmt(vals):return '|'.join('%.3f'%(100*x) for x in vals)
    for tag in MODELS:
        u=read(R/f'{tag}_results.json')
        c['models'][tag]={k:v for k,v in u.items()if k!='sets'}
        t.append('|'+tag+'|'+'|'.join(('✓ ' if ok else '× ')+('%.5g [%.5g, %.5g]'%tuple(y))for ok,y in zip(u['passes'],u['primary']))+'|')
        for subset,r in u['sets'].items():
            for k,q in r['axis'].items():
                a.append(f"|{tag}/{subset}/{k}|{r['n']}|"+fmt([q[h]for h in ['A','B','C','wrong','energy']])+f"|{q['rms']:.5g}|{100*q['vsadd'][2]:.3f}|")
            for l,q in r['early'].items():
                y=r['rescue']['both'+l]
                b.append(f'|{tag}/{subset}/{l}|'+fmt(q['joint']+[q['C'],y['gain']])+f"|{y['saved']}/{y['hurt']}|")
        for k,q in u['sets']['all']['clamp'].items():g.append(f"|{tag}/{k}|{q['E']:.7g}|{q['color']}|{q['token']}|{100*q['drop']:.3f}|")
    lines=(R/'case_results.jsonl').read_text('utf8').splitlines()
    assert len(lines)==1728
    for i,h in enumerate(lines):
        v=json.loads(h);assert v['model']==list(MODELS)[i//576] and v['i']==i%576 and len(v['result'])==57
    (R/'tables.md').write_text('\n'.join(t+['']+a+['']+b+['']+g)+'\n','utf8')
    write(R/'conclusion.json',c)
    files=[f for f in R.rglob('*')if f.is_file()and f.name!='final.json']+list(src.glob('p4738*.*'))
    write(R/'final.json',dict(sha256={str(f.relative_to(ROOT)):sha(f)for f in files},
        retain='local; protocol + raw panel, axes and maps, sealed predictions, score tensors, checks and scripts retained for audit; derived summaries and plot reproducible'))
    for k,v in read(R/'final.json')['sha256'].items():assert sha(ROOT/k)==v
    print(c['run'],len(files),len(lines))
if __name__=='__main__':finish()
