from p4671_base import *
import p4612_base as runner
import p4609_stream as s
from p4609_stream import t

@t.no_grad()
def screen():
    rows=read(B/(s.tag+".json"))
    order=sorted(range(len(rows)), key=lambda i:len(rows[i]["ids"]))
    s.init_scores()
    logits=np.empty((len(rows),11),dtype=np.float32)
    # Keep shorter names together to avoid long padded streams.
    for j,start in enumerate(range(0,len(rows),4300)):
        indices=order[start:start+4300]
        x,last=runner.inputs([rows[i]["ids"] for i in indices])
        for k in range(40):
            s.fwd(x,k,48)
            if k%4==0:s.log(f"panel {j} B{k}",int(98*(start+len(indices)*(k+1)/40)/len(rows)))
        logits[indices]=s.score(x,last).cpu().numpy()
        del x,last
    assert np.isfinite(logits).all()
    np.save(s.out/"scores.npy",logits)

if __name__=="__main__":
    if sys.argv[1]=="freeze":
        seal([B/k for k in ("source.json","protocol.md","panel.json","qwen.json","glm.json")]+
             [code/k for k in ("p4671_screen.py","p4671_base.py","p4612_base.py","p4609_stream.py","p4609_panel.py")]+
             [P/"p4609"/(k+".json") for k in models],"seal.json")
    else:run(screen)
