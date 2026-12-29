"""P4746 local review tables, row ledger and reproducibility manifest."""
from p4746_score import *
def finish():
    stats={k:read(R/f'{k}_metrics.json')for k in MODELS}
    common=read(R/'joint.json')
    dec=read(R/'decomposition.json')
    specific={k:read(R/f'{k}_specific.json')for k in MODELS}
    lines=['# P4746 原始对照与分母','主判 384 组，每组 8 名。其余为分层和探索。主池 diff、same 仅代表两个同色错物，季节关系仅在新增 53 组定义。']
    def table(title,head,f):
        lines.extend(['','### '+title,'','|模型|'+head+'|','|---'*(2+head.count('|'))+'|'])
        for k,v in stats.items():
            for row in f(k,v):
                lines.append('|'+k+'|'+'|'.join(f'{x:.7f}'if isinstance(x,float)else str(x)for x in row)+'|')

    table('四项冻结主判，每相邻两行的双侧 99.5833% 区间下界须同为正',
        '对比|平均值|下界|上界|正向组数/384',lambda k,v:[[n,*z.values()]for n,z in v['tests'].items()])
    table('主池物名方向 U。B0 到 B7 累积，阻断后按实测分支差加回',
        '状态|自然|阻断|只补注意力|只补MLP|换参照二自然|换参照三自然',
        lambda k,v:[['hs'+str(i),*[v['qual']['main']['U'][p+str(i)][0]for p in ('natural','noHistory','att','mlp')],*v['qual']['main']['U']['natural'+str(i)][1:]]for i in range(1,9)])
    table('按资格的物名、深层入口新增方向及窗口实际写入。Shapley 仅是端点向量分摊',
        '材料|行数|hs0|hs8|禁回看|hs14|注意力份额值|MLP份额值|入口U|删窗口|删近邻|窗口平方和|近邻平方和|窗口U',
        lambda k,v:[[n,z['n'],*[z['U'][l][0] for l in ('embed','natural8','noHistory8','h14')],*dec[k]['subsets'][n]['U_shapley'][4:6],
            *[z['U'][l][0]for l in ('arm0','arm1','arm2')],*dec[k]['subsets'][n]['energy'],dec[k]['subsets'][n]['writeU'][0]]for n,z in v['qual'].items()if z])
    table('hs8 仅更换物名位置。误差越小越好，后四列为深层入口 U',
        '材料|行|禁回看误差|补注意力|补MLP|禁回看|补注意力|补MLP|自然',
        lambda k,v:[[n,z['early']['n'],*z['early']['error'],*z['early']['U']]for n,z in v['qual'].items()if z and z['early']])
    table('按层累加特征的提前预测，能量恢复为一减相对平方误差',
        '材料|累计至|余弦|错配余弦|范数比均值|能量恢复',
        lambda k,v:[[n,p,*f]for n,z in v['qual'].items()if z for p,f in z['forecast'].items()])
    table('主池真实干预，KL 对自然全词表计算，恢复份额相对 delete 的分差误差',
        '操作|分差MSE|恢复份额|KL|候选变动|原对被删坏后救回|新增损伤',
        lambda k,v:[[arm,*[v['qual']['main'][t][i]for t in ('MSE','skill','KL','changed')],*[v['qual']['main']['behavior'][t][i] for t in ('back','harm')]]for i,arm in enumerate(v['arms'])])
    def row(n,t,z):
        return [n,t,z['n'],z['correct'],z['lost'],*[z['back'][i]for i in (3,4,5,6,7,8,9,12)],*[z['harm'][i] for i in (4,6,7,8)],*z['trueOnly'],*z['falseOnly']]
    head='材料|端点|行|原对|删除致错|自身救|预测救|预测错配救|别名救|错物1救|错物2救|随机救|等幅预测救|预测损|别名损|错1损|错2损|仅真胜1|仅真胜2|仅错1|仅错2'
    table('单模型资格。behavior 为候选，full 为全词表首词元。dual 指同株两名两属性全对，quad 指整组全对',head,
          lambda k,v:[row(n,t,z[t])for n,z in v['qual'].items()if z for t in ('behavior','full')])
    table('共同资格。qualified 开头的两行为各模型单独供体资格。jointSame 与 jointBothControls 要求三模型共同答对接收物及相应错物',head,
          lambda k,v:[row(n,t,z[t])for n,z in common[k].items()for t in ('behavior','full')])
    table('事后检验。clean 去除跨名型词片交集，trigram 再去各对自身名称的连续三个英文字母重合，matched 匹配同科与供体长度',
          '材料|行|组|hs0|hs8|无回看|hs14|入口|删窗口|删近邻|预测救援入口|原对|早期损伤|补注意力救|补MLP救',
          lambda k,v:[[n,z['n'],z['groups'],*z['U'],*([z['shallow']['correct'],z['shallow']['lost'],*z['shallow']['rescued'][2:]]if z['shallow']else ['—']*4)]for n,z in specific[k].items() if n!='secondary'])
    table('探索性分差误差对照，前者减后者，沿用主判区间，不另作确认',
          '对照|均值|下界|上界',lambda k,v:[[n,*a]for n,a in zip(['错1−别名','错2−别名','随机−别名','配平错配−配平预测','删−配平预测','hs0−hs14','反向−预测','原预测−配平预测','删−别名'],specific[k]['secondary'])])
    table('事后用另一名称预测各物体的写入，匹配本名真实方向。候选为同色四物另一名型，数值只作读出诊断',
          '材料|特征截至|行|首位真名数|首位率|真名余弦|对照1|对照2|对照3|全实测首位率',
          lambda k,v:[[name,p,*z['forecast'],z['actual'][2]]for p,t in read(R/f'{k}_transfer.json').items()for name,z in t.items()])
    table('全词表首词元。宽松仅规范大小写和两端空白，月份不折算成季节',
          '材料|行|颜色词|季节词|月份词|严格正确|宽松正确|最常见首词元',
          lambda k,v:[[name,z['exact']['n'],z['color'],z['seasons'],z['months'],z['exact']['correct'],z['normalized']['correct'],str(z['frequent'][:3]).replace('|','/')]for name,z in read(R/f'{k}_format.json')['sets'].items()])
    table('事后独立参照与绝对方向损失，按组均值，探索性95%区间',
          '材料|组|自然减删目标|下界|上界|自然减删近邻|下界|上界|预测减删目标|下界|上界',
          lambda k,v:[[name,z['groups'],*sum(z['values'][8:11],[])]for name,z in read(R/f'{k}_robust.json')['groups'].items()])
    (R/'tables.md').write_text('\n'.join(lines)+'\n','utf8')
    if 'tables'in sys.argv:return
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for tag in stats:
            d=R/tag;doc=read(R/f'{tag}.json');s=np.load(d/'main.npz');m=np.load(d/'metrics.npz')
            x=s['logits'];t=s['tokens'];y=m['winners'];loss=m['costs'];sub=m['sub']
            ss=np.load(d/'scores.npz');rowsub={int(q):i for i,q in enumerate(sub)}
            X=ss['logits'];T=ss['tokens']
            for i,row0 in enumerate(doc['rows']):
                j=rowsub.get(i)
                case=dict(model=tag,index=i,input=row0['text'],gold=vocab[row0['gold']],group=row0['group'],actual=t[:,i].tolist(),
                    natural=x[0,i].tolist(),hit=bool(y[0,i]==row0['gold']),winners=[vocab[int(a)] for a in y[:,i]],mse=loss[:,i].tolist(),
                    shallow=None if j is None else dict(logits=X[:,j].tolist(),tokens=T[:,j].tolist()))
                file.write(json.dumps(case,ensure_ascii=False,allow_nan=False)+'\n')
    cases=(R/'case_results.jsonl').read_text('utf8').splitlines()
    assert len(cases)==11760
    for i,line in enumerate(cases):
        a=json.loads(line);assert a['model']==list(MODELS)[i//3920]and a['index']==i%3920 and len(a['actual'])==14
    for tag in stats:
        assert max(read(R/f'{tag}_verify.json').values())<.01
        for k,h in read(R/tag/'done.json').items():assert sha(R/tag/k)==h
    for k,h in read(R/'seal.json').items():assert sha(ROOT/k)==h
    run='p4746-'+sha(R/'seal.json')[:16]
    write(R/'conclusion.json',dict(run=run,created=time.strftime('%F %T'),status='local_only',numpy=np.__version__,git='4cf790797bfc30ef4e8554fbc570b4892d730df6 plus local hashes',models=stats,controls='joint.json',protocol='protocol.md',summary=(R/'README.md').read_text('utf8').split('### 结果及意义')[-1]))
    files=[x for x in R.rglob('*') if x.is_file()and x.name!='final.json']+list(src.glob('p4746*.py'))
    write(R/'final.json',dict(run=run,sha256={str(p.relative_to(ROOT)):sha(p)for p in files},retain='Research data and final results: frozen panels, hash manifest, forecasts and upstream features, native write deltas and shallow traces, causal arms, raw scores, controls, checks and failure evidence.'))
    for k,h in read(R/'final.json')['sha256'].items():assert sha(ROOT/k)==h
    print(run,len(cases),len(files),flush=True)
if __name__=='__main__':finish()
