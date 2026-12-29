from p4705_predict import *
import json
def build_table():
    data=dict(prompt=[x['text']for x in read(R/'qwen.json')['rows'][512:]],rows=[])
    for tag in MODELS:
        f=R/tag[0]
        a=np.load(f/'test.npz')
        b=np.load(f/'pred.npz')
        y=response(a)
        xs=[center(a['Sm1']),center(a['Sp1']),y[:,:11],b['h8'][:,:11],b['h14'][:,:11]]
        data['rows'].append([[int(a['base'][i].argmax()),int(a['goal'][i].argmax()),round(y[i,22],7)]+
                              [np.rint(v[i]*1000).astype(int).tolist()for v in xs]for i in range(n)])
    template=Path(__file__).with_suffix('.html').read_text('utf8')
    html=template.replace('@@DATA@@',json.dumps(data,separators=(',',':'),allow_nan=False).replace('<',r'\u003c'))
    (R/'inspect.html').write_text(html,encoding='utf8')
if __name__=='__main__':build_table()
