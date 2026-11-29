const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const dir = path.resolve(process.argv[2]);
  const view = JSON.parse(await fs.readFile(path.join(dir, 'view-check.json'), 'utf8'));
  const lines = async file => (await fs.readFile(path.join(dir, file), 'utf8')).trim().split(/\r?\n/).map(JSON.parse);
  const old = new Map((await fs.readFile(path.join(path.resolve(process.argv[3]),'native-answers.jsonl'),'utf8')).trim().split(/\r?\n/).map(JSON.parse).map(r=>[r.case_id,r.output]));
  const fresh = new Map((await lines('native-answers.jsonl')).map(r=>[r.case_id,r.output]));
  const answers = new Map((await lines('panel.jsonl')).map(q=>[q.case_id,q.source?old.get(q.source):fresh.get(q.case_id)]));
  assert.equal(answers.size,124);
  assert.equal(fresh.size,104);
  process.env.TEMP = process.env.TMP = path.join(dir, 'browser-tmp');
  await fs.mkdir(process.env.TEMP, {recursive:true});
  const browser = await chromium.launch({headless:true, executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page = await browser.newPage(), errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    const ready = key => page.waitForFunction(k => document.getElementById('fig').dataset.ready === k, key);
    const fig = page.locator('#fig');
    const select = (i, position, field) => page.evaluate(([i,p,f]) => {
      const obj = document.getElementById('item');
      obj.value = String(i);
      document.getElementById('pos').selectedIndex = p;
      document.getElementById('field').value = f;
      obj.dispatchEvent(new Event('change'));
    }, [i, position, field]);
    await page.goto(pathToFileURL(path.join(dir,view.page)).href + '#' + encodeURIComponent(view.checks[0].id));
    await ready(view.checks[0].id + '/3/embed');
    assert.equal(await page.locator('#item option').count(), view.n);
    for (const [i,c] of view.checks.entries()) {
      await select(i,c.position,c.field);
      await ready([c.id,c.position,c.field].join('/'));
      assert.ok(answers.has(c.id));
      assert.ok((await page.locator('#details').textContent()).includes(JSON.stringify(answers.get(c.id))));
      assert.deepEqual(await fig.evaluate(f => [f.data[0].z.length, f.data[0].marker.cmin, f.data[0].marker.cmax]), [5120,-view.scale,view.scale]);
      await fig.evaluate((f,i) => f.emit('plotly_click',{points:[{pointNumber:i}]}), c.coordinate);
      assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()), c);
    }
    const id='unknown-seedless/cultivar/1/0', idx=view.checks.findIndex(c=>c.id===id);
    await select(idx,1,'embed'); await ready('missing/'+id+'/1');
    assert.equal(await page.locator('#raw').textContent(),'无');
    await select(idx,5,'embed'); await ready(id+'/5/embed');
    assert.ok((await page.locator('#details').textContent()).includes('旧题实采定位文本'));
    await page.fill('#find','F32-137');
    assert.equal(await page.locator('#item option').count(),12);
    await page.waitForFunction(()=>document.getElementById('fig').dataset.ready?.startsWith('code/')||document.getElementById('fig').dataset.ready?.startsWith('missing/code/'));
    await page.fill('#find','unmatched-193'); await ready('empty'); assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:view.n,checked:answers.size,old:20,missing:true,empty:true,errors}));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
