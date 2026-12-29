from p4702_predict import *
for tag in sys.argv[1:] or MODELS:
    file=R/tag[0]/'pred.npz'
    ref=np.load(file)
    candidate=predict(tag,False)
    dif=max(float(np.max(abs(value-ref[k]))) for k,value in candidate.items())
    print(tag,'max abs',dif)
    assert dif<1e-6
