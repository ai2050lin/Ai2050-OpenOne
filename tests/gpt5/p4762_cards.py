"""Human-readable catalog. No semantic labels inferred from token strings."""
from p4762_atlas import *
def make(k):
    db=read(release/f'{k}.json');q=read(R/f'{k}_results.json')
    d=R/k;g=read(d/'communities.json')
    lines=[f"# {MODELS[k].name} · 原生功能卡 · P4762",f"运行 `{db['run']}`，快照 `{db['snapshot']}`。所有编号从 0 起，提示末位，第一步。",
        "## 发现名单","社区由发现集前 16 的重复归因产生。表中只列各群加权度前三。支持数指发现集中至少同时入榜两个核心成员的行数。C01 是唯一接受本轮新群验证的对象。完整成员及其他位置缺测范围见 [数据]("+k+".json)。",
        "| 群 | 核心 / 未截断 | 支持 / 1024 | 代表成员 |","|---|---:|---:|---|"]
    for n,c in enumerate(g['communities'],1):
        lines.append(f"| C{n:02} | {c['size']} / {c['full']} | {c['support']} | {' · '.join(c['members'][:3])} |")
    lines+=['','## 因果测量','各行是不同的关断操作，数值为原首选对数概率损失，正数表示关断使原首选减弱。只有自然文本有独立留出及区间。极端支持和反例为留出行号，按观测效果选出。','| 关断 | 留出均值 [95%区间] | 翻转 / 512 | 颜色 | 形状 | 质地 | 类别 | 多义 | 最大 / 最小行 |','|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for edge in db['links']:
        if 'lossCI'not in edge:continue
        m,l,h=edge['lossCI']
        a=edge['panels']
        lines.append(f"| {edge['source']} | {m:+.5f} [{l:+.5f}, {h:+.5f}] | {a['validation']['flips']} | "+' | '.join(f"{a[t]['loss']:+.5f}" for t in [*tasks,'poly'])+f" | {edge['strongest']['id']} / {edge['opposite']['id']} |")
    lines+=['','## 固定上游头与补回路径','本轮只测下列头。两组激活均用未受损原值补回，未证实完整中介。',f"选择 {' '.join(db['groups']['P4733.selected']['ids'])}，对照 {' '.join(db['groups']['P4733.control']['ids'])}。"]
    for e in db['links'][-2:]:
        lines+= [f"- 补回 {e['target']} 相对只关头 {e['rescueCI'][0]:+.7f} nat，相对补回匹配组 {e['vsControl'][0]:+.7f} nat。联合判据通过 {e['passed']}。"]
    lines+=['','## 新群与历史单元','高低点为留出激活极值所在行。上游两列为关闭指定头或对照头后平均绝对激活变化。最后两列为单位正写入的结构投影极值，负激活时贡献符号反转。未计末层 RMS 分母及后续动态响应。','| 单元 | 高 / 低行 | 选头 | 对照头 | 正端 token | 负端 token |','|---|---|---:|---:|---|---|']
    for u in dict.fromkeys(db['groups']['P4762.C01']['ids']+db['groups']['P4732.trio']['ids']+db['groups']['P4752.shared']['ids']):
        v=db['nodes'][u];x,y=v['meanAbsShiftHeadAndCtrl']
        def tok(key):
            tid,w,coeff=v['structural'][key][0]
            return f"{tid} {ascii(w) if not w.isprintable() else repr(w)} ({coeff:+.3f})".replace('|','&#124;')
        lines.append(f"| {u} | {v['high']['row']} / {v['low']['row']} | {x:.5g} | {y:.5g} | {tok('high')} | {tok('low')} |")
    lines+=['','## C01 的逐题记录',f"同时满足原定逐题判据的行号共 {len(q['covered'])} 条。逐题通过与恢复原首选是不同判据。",', '.join(map(str,q['covered']))or'无。']
    out=release/f'{k}.md'
    out.write_text('\n'.join(lines)+'\n','utf8')
if __name__=='__main__':
    for k in MODELS:make(k)
