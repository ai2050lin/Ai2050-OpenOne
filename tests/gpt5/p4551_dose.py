"""Sidecar for P4551 donor metadata. Main field preserved. Only W,Y cols 0 and 1 used the recipient's source row."""
from p4551_base import *
def run(d,store):
    p=roster();n=len(p['items'])
    f=np.load(D/'native/local/field.npz');original=f['dose']
    corrected=original.copy()
    corrected[:,1::2,:2]=original[np.arange(n*8)^1,::2,:2]
    require(np.array_equal(corrected[:,:,2:],original[:,:,2:]),'effect data')
    single=f['single'];width=np.array([v['pos'][6]-v['pos'][4]for v in p['styles']['alone']]).reshape(n,8)
    spans=width[:,[0,1,4,5]].ravel();cut=np.cumsum([0]+spans.tolist());require(cut[-1]==len(single),'boundaries')
    expected=np.empty((n*8,4,2))
    for i in range(n):
        bank=[]
        for token in range(4*i,4*i+4):
            v=unpack(single[cut[token]:cut[token+1]])
            bank.append(v[:,0]-v[:,1])
        for j in range(8):
            length=int(width[i,j]);r=j//4
            for a in range(4):
                b=bank[(r^(a//2))*2+((j^a)%2)]
                indices=[int(np.floor(k*(len(b)-1)/(length-1)+.5))for k in range(length)]
                expected[8*i+j,a,0]=np.square(b[indices]).sum()
    m=expected[...,0]
    expected[:,:,1]=np.sqrt((m+m[:,[1,0,3,2]])/(2*m))
    relative=np.max(abs(corrected[:,:,:2]/expected-1),axis=(0,1))
    target=m*expected[:,:,1]**2
    actual=corrected[:,:,2].astype(float)
    gap=np.max(abs(actual/target-1))
    print('metadata max relative errors',relative,'effect dose vs ideal',gap)
    require(np.max(relative)<2e-6 and gap<.025,'dose recomputed')
    require(np.array_equal(original[:,1::2,:2],original[:,::2,:2]),'diagnostic source')
    pack(d,'dose.npz',dict(corrected=corrected,expected=expected),store)
if __name__=='__main__':
    desc=dict(scope='Offline correction to P4551 raw dose diagnostic. Computation used shifted row for W and Y. Their first two metadata columns repeated unshifted source norm squared and scale. Repair only those metadata from the paired source; independently recompute from each saved BF16 span in FP64. Keep displacement, energy, dot, all predictions and primary data unchanged. Relative errors <2e-6, actual BF16 energy within .025 relative to ideal. No model changes.')
    calc(protocol('dose',desc,['dose'],['roster','native']),run)
