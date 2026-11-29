"""Read six linked GRIN colour lists and the five UK NFC flesh-filter result lists."""
from urllib.parse import urlencode,urljoin
from apple_flesh_tables import page,clean
from apple_flesh_fetch import D,UK,US,fetch,read,save
import sys,time
def uk():
    p=page('uk-descriptors');form=p.xpath('//form')[0]
    fields=[(i.get('name'),i.get('value','')) for i in form.xpath('.//input[@type="hidden"]') if i.get('name')]
    field=next(x for x in fields if x[1]=='flesh_col')[0];i=field.split('[')[1].strip(']')
    select=form.xpath('.//select[@name=$s]',s='input1['+i+'][]')[0]
    values=[o.get('value') for o in select.xpath('option') if o.get('value')]
    save(D/'uk-options.json',dict(flesh_field=field,choices=values,method=form.get('method'),action=form.get('action')))
    for v in values:
        fetch('uk-list-'+v.lower(),urljoin(UK,form.get('action')),urlencode(fields+[(select.get('name'),v)]).encode())
        time.sleep(.5)
    fetch('uk-az',urljoin(UK,'acc_az.php'))
def us():
    cs=read(D/'us-codebook.json')
    for key in ['6+6','5+5','7+7','3+3','4+4','1+1']:
        fetch('us-code-'+key[0],cs[key]['url'])
if __name__=='__main__':
    (uk if sys.argv[1]=='uk' else us)()
