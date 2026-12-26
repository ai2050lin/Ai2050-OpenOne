"""Secondary tests. Do group activations change or do readers change?"""
from p4667_run import *
import sys
def prepare():
    check_write(B,12<<30)
    assert not (B/'cross.json').exists()
    files=[Path(__file__),B/'seal.json',B/'supplement.md']
    for tag,folder in [('qwen',Q),('glm',G)]:
        files.append(B/(tag[0]+'d')/'done.json')
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        base=[v for v in read(B/(tag+'.json'))['rows'] if v['frame']=='B']
        alt=[]
        for v in base:
            name=['peel color','pulp color','blossom color','foliage color','leaves arrangement'][v['role']]
            text=v['text'].split('Query:')[0]+'Query: '+name+'\nResult:'
            ids=tok.encode(text).ids
            assert len(ids)==len(v['ids']) and ids[:v['pos']+1]==v['ids'][:v['pos']+1]
            alt.append(dict(v,text=text,ids=ids,frame='C'))
        path=B/(tag+'_cross.json')
        write(path,base+alt);files.append(path)
    write(B/'cross.json',dict(time=time.strftime('%F %T'),files={str(p.relative_to(ROOT)):sha(p)for p in files},note="""追加探索。两个后置模板 B、C 等长换问词，叶序只改单复数。复核 B 的 U 及原剂量 D 端点至 .005。对每组在上游受损背景中交换同物另一问题的末位残差修正 w，读出 Fq(w)=干预减受损，条件化写入与后续读出按两顺序平均分解，主读尺红减绿，十一色作参照。各题差投影分账，保留两项交互，不能当作独立路径。另检验两问题群同救与单救之和的偏差。所有群均沿用原发现。"""))
@t.no_grad()
def cross():
    rows=read(B/(s.tag+'_cross.json'))
    d=runner.verify(s.tag[0]+'d');ref=runner.verify(s.tag[0]+'t')
    write(s.out/'extra.json',dict(protocol=sha(B/'cross.json'),dev=sha(d/'done.json'),main=sha(ref/'done.json')))
    frozen=np.load(d/'freeze.npz')
    s.cols+=read(B/(s.tag+'.json'))['order']
    s.init_scores()
    n=len(rows);ix=ar(n)
    pos=gpu([v['pos'] for v in rows])
    index={(v['i'],v['frame'],v['role']):i for i,v in enumerate(rows)}
    def source(offset):
        out=[]
        for v in rows:
            j=v['role'];o=(j+offset)%2 if j<2 else 2+(j-2+offset)%3
            out.append(index[v['i'],v['frame'],o])
        return gpu(out)
    dest=[source(i)for i in range(3)]
    x,last=runner.inputs([r['ids']for r in rows])
    s.log('inputs'+str(n),1)
    for k in range(12):
        s.fwd(x,k,40);s.log('B'+str(k),2+k)
    with s.layers(12)as (l,):
        u=[];idx=gpu(frozen['idx'])
        for a in range(0,n,40):
            h=x[a:a+40];y,z=s.tapped(l,h)
            u.append(z[ar(len(h)),pos[a:a+40]][:,idx]);h.copy_(y)
        del y,z,h
        delta=(t.cat(u)-gpu(frozen['mean']))@l.mlp.down_proj.weight[:,idx].T
        fixed=max(float((delta-delta[dest[1]]).abs().max()),float((delta[:n//2]-delta[n//2:]).abs().max()))
        assert fixed<.005
        bad=x.clone();bad[ix,pos]-=delta
    arms=None;names=[];sources=[]
    for k in range(13,40):
        with s.layers(k)as (l,):
            z,_=forward(l,x,last,False)
            b,mem=forward(l,bad,last,arms is not None)
            if arms is not None:replay(l,arms,sources,last,mem)
            del mem
            if k in (20,28,34):
                key='D'+str(k)
                ids=gpu(frozen[key]);w=l.mlp.down_proj.weight
                change=t.stack([(z[:,g]-b[:,g])@w[:,g].T for g in ids])
                new=[]
                def arm(name,d):
                    new.append(bad[ix,last]+d)
                    names.append(key+name);sources.append(0)
                for alt,src in enumerate(dest):
                    for j in range(7):arm(f'x{alt}_{j}',change[j,src])
                for i,j in [(0,1),(2,3),(2,4),(3,4)]:arm(f'pair{i}{j}',change[i]+change[j])
                arms=t.cat(([arms] if arms is not None else [])+[t.stack(new)])
                del change,new,w
            del z,b
        t.cuda.synchronize()
        if k in (20,28,34):t.cuda.empty_cache()
        s.log('B'+str(k),14+int((k-13)*3.1))
    a=s.score(x,last);b=s.score(bad,last)
    values=t.stack([s.score(h[:,None],t.zeros_like(last))for h in arms])
    base=np.load(ref/'effects.npz')
    sel=np.array([r['frame']=='B'for r in read(B/(s.tag+'.json'))['rows']if not r['dev']])
    assert sel.sum()==n//2
    audit=dict(fixed=fixed,clean=float(abs(cpu(a[:n//2])-base['clean'][sel]).max()),bad=float(abs(cpu(b[:n//2])-base['bad'][sel]).max()))
    prev=base['values'];lookup=list(base['names'])
    audit['arms']=float(max(abs(cpu(values[names.index(f'D{k}x0_{j}'),:n//2])-prev[lookup.index(f'D{k}save{j}'),sel]).max()for k in (20,28,34)for j in range(7)))
    write(s.out/'audit.json',audit)
    assert max(audit.values())<.005 and t.isfinite(values).all(),audit
    np.savez(s.out/'cross.npz',clean=cpu(a),bad=cpu(b),scores=cpu(values),names=names,src=cpu(t.stack(dest)))
if __name__=='__main__':
    runner.B=B
    if sys.argv[1]=='freeze':prepare()
    else:
        for obj in [read(B/'cross.json')['files'],read(B/'seal.json')]:
            for k,h in obj.items():assert sha(ROOT/k)==h
        runner.start(cross)
