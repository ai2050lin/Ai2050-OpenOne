"""P4515 uniform flower screen. Right pad every sequence, reuse P4514 identical rows."""
from p4515_base import *
from tokenizers import Tokenizer
FORMS=[('Give the typical color of the requested part of this plant in one English word.\nPlant:\n','\nPart:\n'),
       ('Which color is typical for the indicated part of this plant? Reply with one English color word.\nPlant name:\n','\nPlant part:\n')]
SUFFIX='\nThe answer is "'
def prompts15(q):
    path=grid.parent.MDL/'tokenizer.json'
    need(all(file_sha(path.parent/k)==q['snapshot']['hashes'][k] for k in ['tokenizer.json','tokenizer_config.json'])
        and inv.mat.ident()['snapshot']==q['snapshot'],'tokenizer files and inherited snapshot')
    tok=Tokenizer.from_file(str(path));hist=read(RD/'questions.json')
    ix={tuple(r['ids']):i for i,r in enumerate(hist)}
    need(len(ix)==len(hist),'unique history')
    out=[];n=0
    for v in ref15():
        if not v['screen']:continue
        for j,(pre,mid) in enumerate(FORMS):
            for key in ['taxon','common']:
                noun=v[key].strip();start=pre+noun+mid;s=start+'flower'+SUFFIX
                enc=tok.encode(s,add_special_tokens=False)
                def span(off,word):
                    z=[i for i,(a,h) in enumerate(enc.offsets) if a<off+len(word) and h>off]
                    need(z and tok.decode([enc.ids[i] for i in z]).strip()==word,'spans '+noun)
                    return z
                u=span(len(pre),noun);w=span(len(start),'flower');pos=[u[-1],w[-1],w[-1]+1,len(enc.ids)-1]
                need(len(enc.ids)<=64 and len(w)==1 and sorted(set(pos))==pos and tok.decode(enc.ids)==s,'span length')
                need(not set(inv.HUES).intersection(re.findall('[a-z]+',s.lower())),'literal color '+noun)
                old=ix.get(tuple(enc.ids),-1)
                if old>=0:
                    h=hist[old]
                    need(h['pos']==pos and h['name']==key and h['noun']==noun and h['gold']==v['gold'] and h['field']=='flower','reuse')
                out.append(dict(case=v['code']+'_'+str(j)+'_'+key,taxon=v['taxon'],family=v['family'],genus=v['genus'],
                  code=v['code'],form=j,name=key,noun=noun,field='flower',text=s,gold=v['gold'],ids=enc.ids,
                  spans=dict(N=u,P=w),pos=pos,old=old,new=n if old<0 else -1))
                n+=int(old<0)
    need(len(out)==8220 and len({tuple(r['ids']) for r in out})==8220,'coverage')
    return out
def anchor15(rows):
    idx=[i for i,r in enumerate(rows) if r['old']>=0]
    need(len(idx)>=16,'controls')
    return [idx[j] for j in np.linspace(0,len(idx)-1,16,dtype=int)]
def screenplan(q,rows):
    spec=dict(goal='Can marker-independent evidence support targetable same-genus, different-color exceptions? P4476-78 did not condition on observation counts. P4514 right pad fixed length confound. Reuse all exact old rows except 16 evenly spaced anchor replays. P4476/77/78 left-padded values for sensitivity only. Unasked means P4476 catalog history and P4476-78 historic questions only. No blind or independence claim.',
     order='Sorted as references screen, P4477 NP and P4478 NP, each taxon then common. Natural English, one step, no color answer. hs0..40 pre final norm at name end, flower, next line, answer end. Right padding 64 batch 8. Store only new rows and 16 anchors; tail fillers discarded. Base scores record 11 group logsumexp plus top2 ids, top2 logits, logZ. Full top unique only. Hard threshold all four correct per species. No filtering on the model for group accuracy. Report separately both species stable across names and frames. Constant and nearby references controls. Stable means agreement with annotations, not established memory.',
     gate='Already calibrated templates. No candidate or selection changes after answers. Hash and exact alignment, hidden anchor equality across all depths and full top score entries 0..14 identical to P4514. Frame and register color response coverage >=.55, overall >=.65. Baseline fact coverage and label frequency alone cannot certify mechanism. Require 20 different-color and 20 same-color strict both-stable genera each >=10 families before any targeted edit research. Hold weights fixed.',
     budget='CUDA Qwen3-14B only, serial <=2700 seconds. Reuse CPU measurements. 16 GiB disk, 12 GiB free GPU, 9 GiB free host; periodic check_write and shared GPU telemetry.')
    p=plan15(q,__file__,spec,[A15])
    p.update(inputsHash=digest(rows),controls=anchor15(rows),n=len(rows),reused=sum(r['old']>=0 for r in rows))
    p['code'].update({k:file_sha(HERE/k) for k in ['p4508_local.py','p4440_order.py','p4474_rescue.py']})
    return p
def align15(rows):
    return [r for r in rows if r['old']<0]+[rows[k] for k in anchor15(rows)]
def load15(rows,l=None):
    def get(root):return np.load(root/('scores.npy' if l is None else 'hs'+str(l)+'.npy'),mmap_mode='r')
    new,old=get(DG),get(RD);v=np.array([r['old'] for r in rows]);m=v<0
    need(np.array_equal([r['new'] for r in rows if r['old']<0],np.arange(m.sum())),'new ids')
    out=np.empty((len(v),*new.shape[1:]),dtype=new.dtype)
    out[m]=new[:m.sum()];out[~m]=old[v[~m]]
    return out
def checks15(q,rows):
    a=load15(rows);z=np.load(DG/'scores.npy')
    idx=[rows[i]['old']for i in anchor15(rows)]
    err=float(abs(z[-16:,:15]-np.load(RD/'scores.npy')[idx,:15]).max())
    need(err==0 and a.shape==(8220,16) and np.isfinite(a).all(),'logits anchor '+str(err))
    valid=(winner15(a,q)>=0).reshape(-1,2,2).mean(0)
    need(valid.min()>=.55 and valid.mean()>=.65,'format gate')
    return dict(err=err,color=valid.tolist(),total=float(valid.mean()))
def capture15(q,rows):
    sub=align15(rows);n=len(sub);added=(-n)%8;sub+=sub[:added]
    idx=[rows[i]['old']for i in anchor15(rows)]
    t,old,log=gpu_entry(DG)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices'];ii=t.arange(8,device='cuda')
        states=[];pos=[];prefix=[]
        for i in range(0,len(sub),8):
            cases=sub[i:i+8]
            padded=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids']))) for v in cases]
            x,mask,rot,k=old.inputs(net,padded);states.append(x);pos.append(k)
            prefix.append([r['spans']['N'][0]-1 for r in cases])
        prefix=t.as_tensor(prefix,device='cuda').flatten()
        need(t.equal(mask,t.ones(64,64,dtype=t.bool,device='cuda').tril().expand_as(mask)),'mask')
        tags=np.array([r['form']for r in sub])
        sample=np.array([np.flatnonzero(tags==j)[0]for j in [0,1]])
        log('ready',1,43)
        for l in range(41):
            check_write(DG,round((41-l)*n*4*5120*2+512*2**20))
            saved=t.cat([x[ii[:,None],p]for x,p in zip(states,pos)])[:n]
            pre=t.cat([x[ii,p] for x,p in zip(states,prefix.view(-1,8))])
            need(t.equal(pre,pre[sample[tags]]),'pre-name causal check '+str(l))
            a=old.bits(saved);d=np.load(RD/f'hs{l}.npy',mmap_mode='r')
            need(np.array_equal(a[-16:],d[idx]),'activation anchor '+str(l))
            np.save(DG/f'hs{l}.npy',a)
            if l<40:
                with net.block(l) as layer:
                    for k,h in enumerate(states):states[k]=old.apply(layer,h,mask,rot)
            if l%3==0 or l==40:log('hs'+str(l),l+2,43)
        np.save(DG/'scores.npy',tr.live.base.util.logits(t,net,saved[:,-1:])[:,0])
        log('finished',43,43)
def checkscreen(q,rows):
    p=screenplan(q,rows)
    need(read(G15/'offline_plan.json')==p and read(DG/'questions.json')==rows,'metadata')
    sha=stageindex15(G15);need(read(DG/'index.json')['checks']==checks15(q,rows),'checks')
    idx=[rows[k]['old']for k in anchor15(rows)]
    for l in range(41):
        a=np.load(DG/f'hs{l}.npy',mmap_mode='r')
        need(a.shape==(p['n']-p['reused']+16,4,5120) and np.array_equal(a[-16:],np.load(RD/f'hs{l}.npy',mmap_mode='r')[idx]),'hidden')
    return sha
def main15():
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['local','plan','verify']);act=arg.parse_args().action
    q=prepare15();stageindex15(A15);rows=prompts15(q);p=screenplan(q,rows)
    if act!='verify':G15.mkdir(exist_ok=True);b.host.freeze(G15/'offline_plan.json',p)
    print('plan',digest(p),p['n'],p['reused'],flush=True)
    if act=='plan':return
    if act=='local':
        check_write(G15,16*2**30)
        need(src.inventory(RD)==read(RD/'index.json')['files'],'P4514')
        with GpuLease():
            DG.mkdir();save(DG/'questions.json',rows);os.environ.update(AI2050_TEST_WORK_DIR=str(DG))
            ix=dict(start=parent.now(),plan=digest(p),state='failed')
            try:
                capture15(q,rows);ix['checks']=checks15(q,rows);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(files=src.inventory(DG),end=parent.now());save(DG/'index.json',ix)
    print(parent.now(),checkscreen(q,rows),checks15(q,rows))
if __name__=='__main__':main15()
