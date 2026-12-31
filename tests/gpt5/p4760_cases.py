"""Trace all strong changes, including off-target harms and counterexamples."""
from p4760_blind import *
def main():
    rr=rows();review=read(R/'review.json')
    q=['# 自由续写逐题对照','','显示主样本每个词两义。按是否四句原样都能回答分组，全部保留。S 为支持，W 为明确另一场景义，G 为引导，U 为未决，O 为其余。按原始条件隐藏判读，见 judged.json，最多八片。截断、双解和其他分类均可回查。','']
    for k,b in review.items():
        t=fragments(k)
        strong=[int(i) for i in test if i//4 in b['strong']]
        changed=[i for i in strong if b['chart'][i][1]=='W']
        harm=[i for i in strong if b['chart'][i][1]=='S'and b['chart'][i][4]!='S']
        print(k,changed,harm)
        q+=[f'## {k}','',f'强资格明确串义行 {changed}，换入后仍支持、回填后降为其他类别的行 {harm}。','']
        for name,keep in [('强资格',strong),('其他',[i for i in test if i not in strong])]:
            q+=['### '+name,'','行 | 目标词 | 场景 | 标签 | 原样 | 换词位 | 禁读 | 联合 | 原始KV回填','|'.join(['---']*9)]
            for i in keep:
                q.append(' | '.join([str(i),rr[i]['word'],rr[i]['scene'],b['chart'][i],*['<code>'+a.replace('&','&amp;').replace('<','&lt;').replace('|','&#124;')+'</code>'if a else '空' for a in t[i]]]))
            q.append('')
    (R/'examples.md').write_text('\n'.join(q)+'\n','utf8')
if __name__=='__main__':main()
