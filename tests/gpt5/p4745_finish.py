"""Tabulate and checksum the offline P4745 packet."""
from p4745_score import *
def finish():
    stats={k:read(R/f'{k}_metrics.json')for k in MODELS}
    common=read(R/'joint.json')
    lines=['# P4745 数据复核表','独立参照使用 D′，真方向 A′−D′，同色错物 C′−D′。主池491个四物组。最后91组只用于压力对照。']
    turn={k:read(R/f'{k}_turn.json')for k in MODELS}
    def table(title,head,f):
        lines.extend(['','### '+title,'','|模型|'+head+'|','|---'*(2+head.count('|'))+'|'])
        for k,v in stats.items():
            for row in f(k,v):
                lines.append('|'+k+'|'+'|'.join(f'{x:.7f}'if isinstance(x,float)else str(x)for x in row)+'|')
    table('冻结主判及双侧99.5833%区间。前两项各需两行同过，预报两行同过',
        '对比|平均值|下界|上界|正向组数/491',lambda k,v:[[name,*z.values()]for name,z in v['tests'].items()])
    table('入口、读出与配平。前三项读出值为余弦差，后三项为真比错的误差减幅占删除缺口比例',
        '材料|行|入口原参照|入口独立|读出原参照|读出独立|读出配平|减误原参照|减误独立|减误配平',
        lambda k,v:[[name,z['n'],*z['entry'],*z['output'],*z['advantage']]for name,z in v['qual'].items()if z])
    table('逐位置平均方向优势。name为物名均值，role为属性词位置，last为末位，write为末位相对hs14新增。零向量无定义',
        '位置与深度|原参照|独立参照',lambda k,v:[[name,*z] for name,z in v['qual']['main']['stages'].items() if name not in ('last0','role0')])
    table('方向反转与保持。冻结注意力或 MLP 时用自由自然响应作参照，own 前缀表示改用该臂重算自身响应',
        '读出|平均差|标准差|正行|负转正中仍正|正转负中仍负|偏离自由RMS|入口非正转正',
        lambda k,v:[[name,*z.values()]for name,z in v['qual']['main']['branches'].items()])
    table('预测 MSE。最后一项为原参照输出减入口，独立入口与原参照转向为预注册目标',
        '材料|预测输入|原入口|独立入口|原输出|原转向',
        lambda k,v:[[name,t,*r]for name,z in v['qual'].items()if z for t,r in z['early'].items()])
    def safety(z):
        return [z['n'],z['correct'],z['omitDamage'],z['damage'],z['restored'],*[z[p][a]for p in ['ind','matched']for a in ['recovered','control','onlyTrue','onlyFalse','added','addedControl']]]
    head='材料|端点|行|原对|减δ损|减2δ损|自身救回|真救|错救|仅真|仅错|真新增损|错新增损|配平真救|配平错救|仅真|仅错|真新增损|错新增损'
    table('单模型行为。替换为减2δ，救回均限替换损伤行，新增损伤限替换仍正确的行',head,
          lambda k,v:[[name,t,*safety(z[t])]for name,z in v['qual'].items()if z for t in ['behavior','tokens']])
    table('跨模型共同资格。known 指组内八名候选正确，hard 还去除名型间词片交集，full 按全词表，both 只要求一个物体两名',head,
          lambda k,v:[[name,t,*safety(z[k][t])]for name,z in common.items()if z and name in ['known','hard','both','full','stressKnown','stressHard','stressFull','bothStress','freshBoth']for t in ['behavior','tokens']])
    table('探索性投影诊断。random为条件高斯投影64次均值，不是模型实测',
          '读出|余弦差|负转正|正转负|偏离入口RMS|与入口相关',lambda k,v:[[name,*z]for name,z in read(R/f'{k}_projection.json').items()])
    (R/'tables.md').write_text('\n'.join(lines)+'\n','utf8')
    if 'tables'in sys.argv:return
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for tag in stats:
            d=R/tag;doc=read(R/f'{tag}.json');s=np.load(d/'scores.npz');e=np.load(d/'early.npz')
            a=np.load(d/'trace.npz');Q=s['logits'];T=s['tokens'];y=a['truth'];w=a['matched'];p=e['hs14']
            for i,row in enumerate(doc['rows']):
                case=dict(model=tag,index=i,input=row['text'],gold=vocab[row['gold']],group=row['group'],actual=T[1,i].tolist(),
                    natural=Q[1,i].tolist(),predicted=p[i].tolist(),target=y[i].tolist(),independent=float(a['output'][i]),
                    matched=float(w[i]),hit=bool(Q[1,i].argmax()==row['gold']),winners=[vocab[int(j)]for j in Q[:,i].argmax(1)])
                file.write(json.dumps(case,ensure_ascii=False,allow_nan=False)+'\n')
    cases=(R/'case_results.jsonl').read_text('utf8').splitlines()
    assert len(cases)==13968
    for i,line in enumerate(cases):
        a=json.loads(line);assert a['model']==list(MODELS)[i//4656]and a['index']==i%4656 and len(a['actual'])==2
    for tag in stats:assert max(read(R/f'{tag}_verify.json').values())<.01
    for k,h in read(R/'seal.json').items():assert sha(ROOT/k)==h
    run='p4745-'+sha(R/'seal.json')[:16]
    write(R/'conclusion.json',dict(run=run,created=time.strftime('%F %T'),status='local_only',numpy=np.__version__,git='4cf790797bfc30ef4e8554fbc570b4892d730df6 plus local hashes',models=stats,controls='joint.json',protocol='protocol.md',summary=(R/'README.md').read_text('utf8').split('### 结果及意义')[-1]))
    files=[x for x in R.rglob('*') if x.is_file()and x.name!='final.json']+list(src.glob('p4745*.py'))
    write(R/'final.json',dict(run=run,sha256={str(p.relative_to(ROOT)):sha(p)for p in files},retain='Panels and snapshot manifest, sealed forecasts and features, native state and switched-token outcomes, late track, interventions and angular paths, exploratory controls, tests and summary.'))
    for k,h in read(R/'final.json')['sha256'].items():assert sha(ROOT/k)==h
    print(run,len(cases),len(files))
if __name__=='__main__':finish()
