"""Post hoc localization. Reuse hs27, regenerate two common prefix states, then B27 only."""
import p4517_base
from p4520_features import *
B20=BASE20/'block';DB20=B20/'local'
def run20(q,m,p,addr):
    t,old,log=gpu_entry(DB20,1200)
    n=len(p)
    def unique(l):return np.concatenate([old20(m,p,l),np.load(D20/f'hs{l}.npy')])
    x0=unique(27);target=unique(28)
    wt,eps=weight20(q);mid=np.load(D20/'projections.npz')['mid'][27]
    ids=[p[j]['spans']['N'][0]for j in range(2)]
    need(len({tuple(x['ids'][:x['spans']['N'][0]])for x in p})==2 and ids==[22,27],'prefix')
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        anchor=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids'])))for v in p[:8]]
        x,mask,rot,_=old.inputs(net,anchor)
        for l in range(27):
            with net.block(l)as layer:x=old.apply(layer,x,mask,rot)
            if l%4==2:log('anchor B'+str(l),l+1,34)
        prefix=x[:2].clone();reuse=t.as_tensor(x0.view(np.int16),device='cuda').view(t.bfloat16)
        log('two prefixes',27,34)
        with net.block(27)as layer:
            D=layer.mlp.down_proj.weight.float()
            W=t.as_tensor(wt,device='cuda',dtype=t.float32)
            np.savez(DB20/'connection.npz',coeff=(W@D).T.cpu().numpy(),norm=D.norm(dim=0).cpu().numpy())
            row=np.zeros((n,64),np.int64)-1;row[:,:42]=addr
            s=np.arange(64)[None,:]
            prefixLen=np.array([v['spans']['N'][0]for v in p])
            need(all(p[(0 if v['form']==1 else 1)]['ids'][:j]==v['ids'][:j]for v,j in zip(p,prefixLen)),'anchor tokens')
            slot=t.as_tensor(row,device='cuda');forms=t.as_tensor([int(v['form']==4)for v in p],device='cuda')
            prefixMask=t.as_tensor(s<prefixLen[:,None],device='cuda')
            before=[];after=[];Z=[]
            def collect(mod,inp):Z.append(old.bits(inp[0][take]))
            def middle(mod,inp):before.append((inp[0][take].float()@W.T).cpu().numpy())
            hooks=[layer.mlp.down_proj.register_forward_pre_hook(collect),layer.post_attention_layernorm.register_forward_pre_hook(middle)]
            try:
                for a in range(0,n,8):
                    idx=np.arange(a,a+8)%n
                    block=slot[idx];take=(block>=0)&t.as_tensor((np.arange(a,a+8)<n)[:,None],device='cuda')
                    r=t.where(prefixMask[idx,:,None],prefix[forms[idx]],reuse[block.clamp_min(0)])
                    out=old.apply(layer,r,mask,rot)
                    after.append(old.bits(out[take]))
                    if a%800==0:log('B27 '+str(a),28+a//800,34)
            finally:
                for hk in hooks:hk.remove()
        key=addr[addr>=0]
        order=np.unique(key,return_index=True)[1]
        need(np.array_equal(np.concatenate(after),target[key]),'B27 output')
        vals=np.concatenate(Z);uniq=vals[order]
        need(np.array_equal(uniq[key],vals)and uniq.shape==(13000,17408),'same prefix')
        err=float(np.linalg.norm(np.concatenate(before)-mid[key])/np.linalg.norm(mid[key]))
        need(err<1.e-5,'mid')
        np.save(DB20/'z.npy',uniq)
        save(DB20/'conclusion.json',dict(unique=len(uniq),matched=len(key),relative=err,control='B27 hs28 exact for all name tokens, repeated products exact.'))
    log('done',34,34)
def main20():
    act=sys.argv[1];need(act in ['plan','local','verify'],'act')
    q=prior20();m,p,h,tr,te=addresses19();addr,_=prefix20(p)
    for head in ['14','10']:
        for form in ['NP','PN']:
            v=[r for r in readcsv16(X20)if r['head']==head and r['form']==form]
            need(max(v,key=lambda row:abs(float(row['share'])))['stage']=='B27_mlp','support')
    spec=dict(common=SPEC20,extra='B27 MLP strongest in all 4 observational comparisons. Earlier records do not include pre-down inputs at name positions. Regenerate one anchor batch through B26 for 2 fixed prefixes only. Assemble hs27 from prefix and missing states. Verify 21136 real name outputs BF16 exact, duplicates exact, relative projected mid <1e-5. Capture native products once. Post hoc CPU test select by discovery signed contribution, compare same number static/energy/random and opposite layout. 1200s GPU cap plus earlier 169s. Total disk <6GiB.')
    plan=plan20(q,__file__,spec,[E20,G20,X20],['p4520_account.py','p4520_features.py','p4508_local.py','p4440_order.py','p4469_cuda.py'])
    print(parent.now(),digest(plan),flush=True)
    if act=='plan':return
    if act=='local':
        with GpuLease():
            d,ix=begin16(B20,plan,True)
            try:
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                run20(q,m,p,addr);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(B20/'offline_plan.json')==plan and read(DB20/'runtime.json')['runtime']==b.runtime_identity(),'identity')
    print(parent.now(),check20(B20))
if __name__=='__main__':main20()
