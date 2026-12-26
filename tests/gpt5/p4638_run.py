from p4638_base import *
import p4638_capture as cap, p4638_gradients as grads,p4638_update as update,p4638_reload as reload
log=s.log
def memory(label,i):
    t.cuda.empty_cache()
    log(label,i)
s.log=memory
def g(doc):
    # Initialise width for mask35 when reading cached inputs.
    s.W=np.load(L/'test1/hs28.npy',mmap_mode='r').shape[1]
    assert s.W==22
    grads.run(doc)
def check(doc):
    cap.run(doc)
    for k,h in read(L/'stopped/manifest.json').items():assert sha(s.out/k)==h,k
if __name__=='__main__':launch(dict(test1=check,grad1=g,update1=update.run,reload1=reload.run)[sys.argv[2]])
