"""Record reproducible colour-margin forecasts and verify lookup of the original cases."""
from close_sibling_capacity import PAGE,ROOT,publish,common_roles,confirm_names,finish,sys
from sibling_colour_margin import OUT,WHY,read

if sys.argv[1]=='archive':
    browser=read(OUT/'browser.json')
    assert len(browser['checked'])==2 and not browser['errors'] and browser['cases']==136
    roles=common_roles() | {'material.json':'evidence','pairs.jsonl':'evidence','fits.json':'evidence'}
    publish(OUT,WHY,roles,['sibling_colour_margin.py','sibling_margin_review.py','sibling_colour_capacity.py',
            'within_class_colour.py','fresh_identity_view.py','fresh_identity_view.html','test_sibling_margin.cjs',
            'build_object_colour_index.py'],sys.argv[2])
elif sys.argv[1]=='memo':
    confirm_names(OUT,['crate','mailbox'],'同类物名十一色分差的跨问法预测')
    finish(OUT,OUT,3190,'同类物名的十一色分差跨问法预测及末层四单元对照',PAGE)
    print('Original-question index and the GPT5 research memo verified.')
else:
    raise ValueError('archive or memo')
