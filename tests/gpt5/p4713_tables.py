from p4713_score import *
def fmt(v,factor=100):
    if v is None:return '缺测'
    if not isinstance(v,list):return str(v)
    a,b,c=v
    if factor==1:return f'{a:.3f} [{b:.3f},{c:.3f}]'
    return f'{a*100:.1f} [{b*100:.1f},{c*100:.1f}]'
def row(vals):return '| '+' | '.join(map(str,vals))+' |'
def table(keys,func,allz):
    lines=[row(['比较','Qwen','GLM','Llama']),row(['---']*4)]
    for k,label in keys:
        lines.append(row([label,*[func(z,k)for z in allz]]))
    return '\n'.join(lines)
def collect(tags=MODELS):
    zs=[read(R/f'{tag}_summary.json')for tag in tags]
    ds=[read(R/f'{tag}_diagnostic.json')for tag in tags]
    b=[z['behavior']for z in zs]
    obs=table([('n','参考色不同的物体组'),('stable','两种单问均稳定的异色组')],lambda z,k:z[k],b)
    for h,label in [('in','组内'),('out','另一组外')]:
        obs+='\n'+row([label+' · 物名目标 / 旁物 / 干扰物']+[' / '.join(map(str,x[h]['nameCounts']))for x in b])
        obs+='\n'+row([label+' · 目标色 / 干扰色 / 其余']+[' / '.join(map(str,[*x[h]['winners'],x[h]['total']-sum(x[h]['winners'])]))for x in b])
        for k,desc,scale in [('nameNet','物名净首选率',100),('net','颜色净首选率',100),('delta','排除减纳入色差',1),('stable','限稳定组的色差',1)]:
            obs+='\n'+row([label+' · '+desc]+[fmt(x[h][k],scale)for x in b])
    for k,label in [('matched','组内减组外的资格效应'),('letter','重命名前减重命名后'),('position','干扰物在先减在后'),('dist','增加两词距离后的分差变化'),('focusControl','另问旁物的资格效应')]:
        obs+='\n'+row([label]+[fmt(x[k],1)for x in b])
    for k,label in [('rename','全局字母互换变色率'),('relation','等资格内外改问变色率')]:
        obs+='\n'+row([label]+[fmt(x['winnerChange'][k])for x in ds])
    axis=table([(k,k+' 共同 / 符号 / 内外 / 交互')for k in ['K','A','native']],lambda z,k:' / '.join(f'{v[0]*100:.1f}'for v in z[k]['energy']),ds)
    src=table(list(zip(pieces,['布局及组号','描述词','物名','提问前六处','三句完整陈述','陈述和提问联合'])),
       lambda z,k: ' / '.join(fmt(z['source'][k][h]['R'])for h in ['K','A']),zs)
    for k,label in [('outer','陈述与提问'),('inner','陈述内部')]:
        src+='\n'+row([label+'交互能量比']+[fmt(z['source'][k]['energy'])for z in zs])
    rescue=table(list(zip(donor+['blind','noise'],['同词换物','同物换词族','同物换句式','三项全换','A/B 全局重命名','等义反转内外','三换用供体原长度','三换用预报方向及长度','乱序'])),lambda z,k:fmt(z['rescue'][k]['R']),zs)
    rescue+='\n'+row(['中点损伤 / 原路径差能量']+[fmt(z['rescue']['scale'])for z in zs])
    met=table([('fixed','固定旧值')]+[(m+h,name+' hs['+h+']')for m,name in zip(scales,['欧氏','注意力','下游割线'])for h in ['0','8','14']],
       lambda z,k:fmt(z['metrics'][k]['mae'])+' / '+fmt(z['metrics'][k]['joint']),zs)
    for k,n in [('euclid14','普通'),('read14','注意力'),('fixed','固定旧值'),('joint','仅三换相对普通')]:
        met+='\n'+row(['割线少错 · '+n]+[fmt(z['gains'][k])for z in zs])
    for k,n in zip(scales,['普通','注意力','下游割线']):
        met+='\n'+row(['事后给真实 K · '+n]+[fmt(z['oracle'][k]['mae'])for z in ds])
    for k in ['0','8','14']:
        met+='\n'+row(['hs['+k+'] 的 ΔK 减误对零']+[fmt(z['dk'][k])for z in zs])
    return [obs,axis,src,rescue,met]
if __name__=='__main__':
    for tab in collect():print(tab+'\n')
