"""Exploratory transfer to directives after both options, with a frozen A reader."""
from p4669_run import *
from collections import Counter

def build():
    check_write(B,32<<30)
    assert not (B/'extra.json').exists()
    files=[Path(__file__),B/'seal.json',B/'prediction.md',B/'secondary.md']
    for tag,folder in [('qwen',Q),('glm',G)]:
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        prompts=[]
        for i,v in enumerate(read(B/'tasks.json')):
            if v['role']==4:continue
            words=['skin color','flesh color']if v['role']==0 else ['flower color','leaf color']
            start='Item:\n'+v['name']+'\nOptions: '
            block=[]
            for order in range(2):
                prefix=start+' / '.join(words[::1-2*order])+'\nUse'
                for focus in range(2):
                    instruction=' first, ignore second.' if order==focus else ' second, ignore first.'
                    text=prefix+instruction+'\nResult:'
                    ids=tok.encode(text).ids
                    split=len(tok.encode(prefix).ids)
                    assert ids[:split]==tok.encode(prefix).ids
                    block.append(ids)
                    prompts.append(dict(i=i,order=order,focus=focus,text=text,ids=ids,split=split))
            assert all(Counter(p)==Counter(block[0])for p in block)
        f=B/(tag+'_tail.json')
        write(f,prompts)
        print(tag,len(prompts),max(len(v['ids'])for v in prompts))
        files.append(f)
    write(B/'extra.json',dict(at=time.strftime('%F %T'),files={str(k.relative_to(ROOT)):sha(k)for k in files},
                              note="""看 Qwen 主结果后独立追加探索。保持 A 的两个属性词，先完整列选项再给 Use first, ignore second 或 Use second, ignore first，顺序和目标正交。读出方向仍按主 A，按来源组排除重合。无新选群。对比同物两真值、末位中点与联合恢复。位置、指令和长度变化，单程四种材料，无推理任务。"""))
@t.no_grad()
def run_tail():
    doc=read(B/(s.tag+'_tail.json'))
    write(s.out/'supplement.json',dict(extra=sha(B/'extra.json')))
    s.cols+=read(B/(s.tag+'.json'))['extra']
    s.init_scores()
    frozen=np.load(P/'p4667'/(s.tag[0]+'d')/'freeze.npz')
    folder=B/('cache_'+s.out.name)
    folder.mkdir()
    x,last=runner.inputs([v['ids']for v in doc])
    ix=ar(len(x))
    end=gpu([v['split']-1 for v in doc])
    branches={}
    check={'prefix':0.}
    for k in range(40):
        if k<20:
            s.fwd(x,k,48)
        else:
            with s.layers(k)as (block,):
                z,mem=forward(block,x,last,k>20)
                if k>20:
                    kv=persist(folder,k,mem)
                    for sets in branches.values():
                        for arm in sets:
                            for ids in ix.split(512):
                                arm[ids]=apply_last(block,arm[ids],last,kv,ids)
                    del kv
                del mem
                h=x[ix,last]
                np.save(folder/f'x{k}.npy',cpu(h))
                if k in layers:
                    opposite=ix^1
                    middle=(h+h[opposite])*.5
                    group=gpu(frozen[f'D{k}'][:5])
                    delta=get_groups(block,(z-z[opposite])*.5,group).sum(0)
                    branches[k]=t.stack([h,h[opposite],middle,middle+delta])
                    pre=x[ix,end]
                    check['prefix']=max(check['prefix'],float((pre-pre[opposite]).abs().max()))
                del z
        s.log('suffix B'+str(k),1+int((k+1)*1.7))
    base=last_score(h)
    scores={str(k):cpu(last_score(v))for k,v in branches.items()}
    check['score_error']=float(max(abs(y[0]-cpu(base)).max() for y in scores.values()))
    np.savez(s.out/'scores.npz',**scores)
    del x,branches
    with t.enable_grad():
        final=h.detach().requires_grad_(True)
        response=last_score(final)
        grad=t.autograd.grad((response[:,8]-response[:,4]).sum(),final)[0]
    check['relative_error']=0.
    for k in range(39,19,-1):
        if k in layers or k==39:
            np.save(s.out/f'gradient{k}.npy',cpu(grad))
        if k==20:break
        prev=gpu(np.load(folder/f'x{k-1}.npy'))
        kv=[gpu(np.load(folder/f'{z}{k}.npy')) for z in 'kv']
        with s.layers(k)as (block,):
            grad,_,err=decompose_step(block,prev,h,last,kv,grad)
        check['relative_error']=max(check['relative_error'],err)
        h=prev
        del kv
        s.log('suffix VJP B'+str(k),70+int((40-k)*29/19))
    write(s.out/'audit.json',check)
    assert max(check.values())<.005,check
if __name__=='__main__':
    runner.B=B
    if sys.argv[1]=='freeze':build()
    else:
        for entries in [read(B/'seal.json'),read(B/'extra.json')['files']]:
            for path,h in entries.items():assert sha(ROOT/path)==h
        runner.start(run_tail)
