"""Append a focused release referencing the unmodified P4762 inventory."""
from p4763_score import *
titles={'before':'自然词前','inside':'词内续写','copy':'明确抄写','color':'无提示颜色','shape':'无提示形状','hintColor':'有标签问色','hintCopy':'有标签抄词'}
def intervals(x):
    return ('%+.4f [%+.4f, %+.4f]'%tuple(x)) if x is not None else '无'
def atlas(k):
    d,doc,rows,fit,hold=getset(k);A=doc['arms'];ix=A.index
    prior=base/'p4762'/f'{k}.json';oldAtlas=read(prior)
    rep=read(R/f'{k}_report.json');panel=rep['panels'];primary=rep['primary'];p=panel[primary]
    q=k=='qwen';g='P4732.trio'if q else'P4762.C01';a='both' if q else'attn'
    lock=read(d/'freeze.json');f=dict(np.load(d/'scores.npz'))
    tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    def token(i):return [int(i),tk.decode([int(i)],skip_special_tokens=False)]
    def sample(i):
        return dict(row=int(i),text=rows[i]['text'][k],original=token(f['ids'][i,0,0]),off=token(f['ids'][i,ix('off'),0]),upstream=token(f['ids'][i,ix(a),0]),restore=token(f['ids'][i,ix('restore'),0]))
    nodes={};groups={};links=[]
    def group(key,ids,op):
        groups[key]=dict(ids=ids,arm=op)
        for u in ids:nodes.setdefault(u,dict(memberOf=[]))['memberOf'].append(key)
    def edge(key,to,op,metric):
        links.append(dict(source=key,target=to,arms=op,metric=metric,primaryCI=p['ci'][metric],
         contexts={b:panel[b]['ci'][metric][0]for b in tasks}))
    group(g,oldAtlas['groups'][g]['ids'],'off')
    group('P4763.head',[f'B{j}/H{u}'for j,u in lock['selected'].items()],'heads' if q else'attn')
    group('P4763.headCtrl',[f'B{j}/H{u}'for j,u in lock['control'].items()],'headsCtrl' if q else'attnCtrl')
    if q:
        group('P4763.mlps',['B31/MLP','B32/MLP'],'mlps')
        group('P4763.joint',groups['P4763.head']['ids']+groups['P4763.mlps']['ids'],'both')
        for j,key in enumerate(groups[g]['ids']):edge(key,'firstToken','u'+str(j),'u'+str(j))
        for j,h in lock['selected'].items():edge(f'B{j}/H{h}','firstToken','h'+j,'h'+j)
        for j in ('31','32'):edge('B'+j+'/MLP','firstToken','m'+j,'m'+j)
        edge('P4763.mlps','firstToken','mlps','mlps')
    else:
        for part in ['early','late']:
            b=[key for key in groups[g]['ids'] if (int(key.split('/')[0][1:])<(37 if k=='glm'else 31))==(part=='early')]
            group('P4763.'+part,b,part);edge('P4763.'+part,'firstToken',part,part)
    edge('P4763.head','firstToken',groups['P4763.head']['arm'],groups['P4763.head']['arm'])
    edge(g,'firstToken','off','off')
    edge('P4763.joint'if q else'P4763.head',g,[a,'restore','alt'],'rescueAdv')
    count=0
    for l in sorted(doc['target'],key=int):
        block=dict(np.load(d/f'B{l}.npz'));v=block['z']
        for j,num in enumerate(doc['target'][l]):
            key=f'B{l}/U{num}';u=v[0,hold,j]
            examples=[sample(hold[u.argmax()]),sample(hold[u.argmin()])]
            nodes[key].update(column=j,forecastColumn=count,contexts={a0:panel[a0]['units'][key]for a0 in tasks},
              structural=oldAtlas['nodes'][key]['structural'],heldExtremes=examples,
              upstream={b:float(np.mean(abs(v[ix(b),hold,j]-u))) for b in (['h29','h32','heads','m31','m32','mlps','both','bothCtrl']if q else['attn','attnCtrl'])})
            count+=1
    examples={a0:[sample(i)for i in panel[a0]['examples']['off']]for a0 in tasks}
    db=dict(schema='native-1.1',run=f'P4763/{k}/'+sha(d/'plan.json')[:16],model=k,snapshot=oldAtlas['snapshot'],
      scope='prompt.last / generation 0 / attention.o_proj.input / mlp.down_proj.input / zero-based',primary=primary,arms=A,
      parent={'release':'p4762','sha':sha(prior),'group':g},evidence=dict(root=R.relative_to(ROOT).as_posix(),scores=sha(d/'scores.npz'),freeze=sha(d/'freeze.json'),
      predictions=sha(R/f'{k}_forecast.npz'),report=sha(R/f'{k}_report.json')),groupVerdict=p['verdict'],groups=groups,nodes=nodes,links=links,examples=examples)
    release.mkdir(exist_ok=True)
    dest=release/f'{k}.json'
    if dest.exists():assert db==read(dest)
    else:write(dest,db)
    render(k,db,rep)

def render(k,db,rep):
    panel=rep['panels'];p=panel[rep['primary']];g=db['parent']['group']
    a=[f"# {MODELS[k].name} · {g} · P4763","",f"运行 {db['run']}。沿用 [P4762](../p4762/{k}.md) 名单。[本版数据]({k}.json) 按相同快照关联旧版。主检验为{titles[rep['primary']]}。所有量以末位第一步为边界。","",
       '## 功能与反例','',
       '正值表示关群使原首选变弱。熵变化为关群减原样，负数表示输出更集中。失/得为原文或抄写目标命中变化。无外部目标的样本只评价响应。极值行是事后选例。','',
       '| 条件 | n | 关群损失 nat [95%] | 超过对照 | 熵变化 | 首选翻转 | 失 / 得 | 损失最大 / 最小行 |','|---|---:|---|---:|---:|---:|---|---|']
    for b,r in panel.items():
        ci=r['ci'];t=r['arms']['off']
        ref=f"{t['lost']}/{t['gained']}"if 'lost'in t else '无'
        x,y=r['examples']['off']
        a.append(f"| {titles[b]} | {r['n']} | {intervals(ci['off'])} | {ci['matched'][0]:+.4f} | {ci['entropy'][0]:+.4f} | {t['flips']} | {ref} | {x} / {y} |")
    a+=['','## 上游与实际补回','','选头 '+', '.join(db['groups']['P4763.head']['ids'])+'，对照 '+', '.join(db['groups']['P4763.headCtrl']['ids'])+'。Qwen 的损伤同时关两个头及 B31、B32 末位 MLP。其他模型只关拟合集选头。正值为补回后原首选 log p 增加。','',
       '| 条件 | 上游关断损失 | 对照优势 | 补 Gate | 补 Up | 补目标群 | 补群胜匹配 [95%] | 救回 / 新伤 | 综合中介 |','|---|---:|---:|---:|---:|---:|---|---|---|']
    for b,r in panel.items():
        ci=r['ci'];s,t=r['recoverAndHarm']['restore']
        a.append(f"| {titles[b]} | "+' | '.join(f"{ci[c][0]:+.5f}"for c in ['both'if k=='qwen'else'attn','upAdv','gateRescue','upRescue','rescue'])+f" | {intervals(ci['rescueAdv'])} | {s}/{r['damaged']} · {t}/{r['n']-r['damaged']} | "+('通过' if r['verdict']['mediated']else'未过')+' |')
    a+=['','## 激活及具体首选的提前预测','','前三列为逐单元激活平方误差相对条件训练均值的降幅。负值说明误差更大。词元命中以模型自然首选和原次选为参照，两个位置独立分类，未要求两个预测 ID 互异。','',
        '| 条件 | 词嵌入 | hs8 | hs14 | 条件常数首 / 次 | hs0 首 / 次 | hs8 首 / 次 | hs14 首 / 次 |','|---|---:|---:|---:|---|---|---|---|']
    for b,r in panel.items():
        v=r['pred']
        a.append(f"| {titles[b]} | "+' | '.join(f"{v[c]['relativeMSEgain']:+.1%}" for c in ['hs0','hs8','hs14'])+' | '+' | '.join('/'.join(map(str,v[c]['firstSecond'])) for c in ['baseline','hs0','hs8','hs14'])+' |')
    a+=['','## 原生单元位置与上下文','','按条件列出留出原始乘积均值，低幅值同样保留。上下游关系强度见数据和逐行记录。组干预未逐项分摊。','',
        '| 单元 | '+' | '.join(titles.values())+' | 关上游平均绝对位移（主条件） |','|---|'+'---:|'*8]
    for u in db['groups'][g]['ids']:
        n=db['nodes'][u]['contexts']
        a.append(f'| {u} | '+' | '.join(f"{n[c]['avg']:+.4f}"for c in tasks)+f" | {n[rep['primary']]['upChange']:.4f} |")
    a+=['','## 解释范围','','同首选、长度差不超过 1、首选概率差不超过 0.1 的无放回配对数如下。少于 50 对不支持配平推断。不同词形、模板位置和原始置信度仍可混杂。','']
    for n,v in rep['matched'].items():
        a.append('- '+n+' '+str(v['n'])+' 对')
    (release/f'{k}.md').write_text('\n'.join(a)+'\n','utf8')
if __name__=='__main__':
    for k in (sys.argv[1:] or MODELS):atlas(k)
