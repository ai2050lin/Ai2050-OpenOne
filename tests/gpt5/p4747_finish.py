"""Local P4747 review packet."""
from p4747_score import *
def tables():
    out=['# P4747 联合干预分母与读数','主判以原模型十一色分差为靶，含自然答错行。下表中 T、L 指阻断后只补注意力或只补 MLP 写入差，再用 hs[8] 预测。末尾 Z 的接收者被阻断。预测器固定其余输入。']
    allstats={}
    for k in MODELS:
        allstats[k]={t:read(R/f'{k}_{t}.json')for t in ('chain','identity','effects','bridge','refs','verify')}
    common=read(R/'joint.json')
    def val(x):
        if isinstance(x,float):return f'{x:.7f}'
        return str(x).replace('|','/').replace('\n',' ')
    def table(title,header,func):
        out.extend(['','### '+title,'','|模型|'+header+'|','|---'*(header.count('|')+2)+'|'])
        for k,w in allstats.items():
            for row in func(k,w):
                assert len(row)==header.count('|')+1,(header,len(row))
                out.append('|'+k+'|'+'|'.join(map(val,row))+'|')
    for nm,title in [('tests','预注册主判。按2、2、3、2行分四项，各子条件均须下界为正'),('diagnostic','探索性差值，不构成新增主判')]:
        table(title,'差值|均值|下界|上界|正向组数/384',lambda k,w:[[j,*p]for j,p in w['chain'][nm].items()])
    table('24臂分差与保护。新增损伤分母为原对且受损基线仍对。前16行以仅留均值为受损基线，后8行以禁回看为受损基线',
          '臂|E|KL|候选正确|删坏|救回|新增伤|全词表正确|删坏|救回|新增伤',
          lambda k,w:[[name,z['E'][i],z['kl'][i],*[v for t in [('delete'if i<16 else 'blocked'),('fullDelete'if i<16 else 'fullBlocked')]for v in
             (z[t]['total'][i],z[t]['lost'],z[t]['rescued'][i],z[t]['added'][i])]] for z in [w['chain']['subsets']['main']] for i,name in enumerate(w['chain']['arms'])])
    table('自然和阻断接收者预测及等能量效果，单位均为55分差MSE',
          '组别|行|X|Z|T|L|阻断无补|真实写入|XZ|ZZ|TZ|LZ|候选|候选随机|近邻|近邻随机',
          lambda k,w:[[name,z['n'],*[z['E'][j]for j in [3,4,5,6,16,18,19,20,21,22]],*z['matched']]for name,z in w['chain']['subsets'].items()])
    table('预报与实际按层拼接向量余弦。末两列为物名干预造成的写入变化中个体项能量占比和对个体变化的减误率',
        '组别|行|X|Z|T|L|X减Z|L减Z|T减Z|个体能量|减误率',
        lambda k,w:[[name,z['n'],*z['cos'],z['individual'],z['predicted']]for name,z in w['chain']['subsets'].items()])
    table('事后有符号投影。参照为自然减禁回看十一色去均值向量。X_total 包含强制组均值的作用，viaX_onZ 仅比较 XZ 与 ZZ',
          '路径|有符号投影比例|相对范数|整体余弦|一减相对平方误差',
          lambda k,w:[[name,*z] for name,z in w['bridge']['main']['vectors'].items()])
    table('事后拆解四物均值依赖，self 仅换本名，others 仅换另三物，joint 四物同时换。仅预测器复算，不是额外原模型干预',
          '输出_来源_对象|行|预测变化RMS|投影比例|减误率|余弦',
          lambda k,w:[[name,*z.values()]for name,z in w['refs']['tests'].items() if not name.endswith('_multi')])
    table('事后受损行中相互独有的救回。X 与 Z 对比，L 与 T 对比',
          '组别|端点|行|原损|X和Z都救|仅X|仅Z|仅L|仅T',
          lambda k,w:[[name,j,z['n'],*[z[j][r]for r in ['lost','both','Xunique','Zunique','Lunique','Tunique']]] for name,z in w['effects']['sets'].items()for j in ('blocked','blockedFull','delete')])
    table('身份面板。strict 要求目标、同季对照和异季干扰三者各自四问两套都对。noOverlap 再要求目标两名无共同词元，withinFamily 要求目标和同季错物同科。缺首要供体排除',
          '组别|端点|行|同季供体数|异季干扰数|原对|干扰致错|真实名恢复|真别名|同季错物|随机|真独有|错独有|真新增损|错新增损',
          lambda k,w:[[name,t,q['n'],z['donors'],z['stressors'],q['original'],q['lost'],*[q['rescued'][i]for i in (2,3,4,6)],q['onlyTrue'],q['onlySame'],q['added'][3],q['added'][4]]for name,z in w['identity']['groups'].items()for t in ('cand','full')for q in [z[t]]])
    table('严格身份诊断及去掉复用最多的异季干扰后。误差计算全部保留行',
          '分层|物种|损失|真救|错救|仅真|仅错|真六分差E|错六分差E|真领先误差|错领先误差',
          lambda k,w:[[name,z['nSpecies'],z['lost'],*z['rescues'][3:5],z['trueOnly'],z['wrongOnly'],*z['errors'][3:5],*z['marginMAE'][3:5]]for name in ['strict','noMajor','noOverlap','sameFamily','newTarget','newTriple']for z in [common[k][name]]if z])
    table('三模型共同资格，仅同一接收者。不同模型供体可以不同。sameTriples 见 joint.json',
          '组别|物种|干扰致错|真救|错救|仅真|仅错',
          lambda k,w:[[name,len(common[name]['species']),z['lost'],*z['rescues'][3:5],*z['exclusive']]for name in ['same','strict','strictFull','noOverlap']for z in [common[name]['readouts'][k]]])
    (R/'tables.md').write_text('\n'.join(out)+'\n','utf8')
    return allstats

def save_cases():
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for tag in MODELS:
            d=R/tag;old=read(prev/f'{tag}.json');fresh=read(R/f'{tag}.json')
            c=np.load(d/'chain.npz');a=np.load(d/'natural.npz');b=np.load(d/'identity.npz')
            qual=np.load(d/'qualified.npz');pairs=np.load(d/'match.npz')['pairs']
            arms=read(d/'arms.json')
            m=len(pairs)*2
            for name,rows,sc,doc in [('main',old['rows'][:N],c,old),('extra',fresh['rows'],a,fresh)]:
                l=sc['logits'];t=sc['tokens'];v=sc['values']
                cl=b['logits'];ct=b['tokens'];cv=b['values']
                for j,r in enumerate(rows):
                    z=l[:,j];tokens=t[:,j];val=v[:,j];valid=True
                    obj=dict(model=tag,panel=name,index=j,text=r['text'],namespan=r['N'],gold=vocab[r['gold']],group=r['group'])
                    if name=='extra'and j>=3*m:
                        idx=j-3*m;grp=idx//2
                        z=cl[:,idx];tokens=ct[:,idx];val=cv[:,idx]
                        obj.update(pair=pairs[grp].tolist(),valid=bool(qual['eligible'][grp]),strict=bool(qual['strict'][grp]))
                        valid=obj['valid']
                    select=z[:,:11].argmax(1)if r['gold']<11 else 11+z[:,11:].argmax(1)
                    obj.update(natural=z[0].tolist(),firstTwo=tokens.tolist(),topValues=val.tolist(),
                        choice=[vocab[k]for k in select],correct=bool(select[0]==r['gold']),
                        exact=bool(tokens[0,0]==doc['cols'][r['gold']][0]))
                    if not valid:obj['exclude']='no same-season control, retain natural only'
                    file.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')
    with (R/'case_results.jsonl').open(encoding='utf8')as file:
        for i,line in enumerate(file):
            r=json.loads(line)
            assert r['model']==list(MODELS)[i//6400]and r['index']==(i%6400 if i%6400<N else i%6400-N)
        assert i+1==19200
def finish():
    stats=tables()
    if 'tables'in sys.argv:return
    save_cases()
    if 'cases'in sys.argv:return
    for tag,v in stats.items():
        assert max(v['verify'].values())<.01
        for f,h in read(R/tag/'done.json').items():assert sha(R/tag/f)==h
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    run='p4747-'+sha(R/'seal.json')[:16]
    write(R/'conclusion.json',dict(run=run,created=time.strftime('%F %T'),status='offline_only',git='4cf790797bfc30ef4e8554fbc570b4892d730df6 + local hashes',
         np=np.__version__,results=stats,protocol='protocol.md',summary=(R/'README.md').read_text('utf8').split('### 结果及意义')[-1]))
    files=[p for p in R.rglob('*')if p.is_file()and p.name!='final.json']+list(src.glob('p4747*.py'))
    write(R/'final.json',dict(run=run,sha256={str(p.relative_to(ROOT)):sha(p)for p in files},
         retain='Reproduction: panel, snapshots, forecast and intervention scripts, precommitted directions, dose and write arrays, natural and switched outputs, eligibility and row ledger. Final results: tables, analysis, audit and report.'))
    for f,h in read(R/'final.json')['sha256'].items():assert sha(ROOT/f)==h
    print(run,19200,len(files),sum(f.stat().st_size for f in files))
if __name__=='__main__':finish()
