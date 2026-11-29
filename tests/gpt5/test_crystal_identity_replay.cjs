const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const dir = path.resolve(process.argv[2]);
  const view = JSON.parse(await fs.readFile(path.join(dir, 'view-check.json'), 'utf8'));
  const lines = async file => (await fs.readFile(path.join(dir, file), 'utf8')).trim().split(/\r?\n/).map(JSON.parse);
  const old = new Map();
  if (process.argv[3]) {
    const data=await fs.readFile(path.join(path.resolve(process.argv[3]),'native-answers.jsonl'),'utf8');
    for (const r of data.trim().split(/\r?\n/).map(JSON.parse)) old.set(r.case_id,r.output);
  }
  const fresh=new Map((await lines('native-answers.jsonl')).map(r=>[r.case_id,r.output]));
  const panel=await lines('panel.jsonl');
  const answers=new Map(panel.map(q=>[q.case_id,q.reuse?old.get(q.reuse):fresh.get(q.case_id)]));
  const transfer=Boolean(process.argv[3]);
  assert.equal(answers.size,transfer?18:44); assert.equal(fresh.size,transfer?15:44);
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
    for (const [i,id] of view.missing.entries()) {
      await select(view.checks.length+i,3,'embed'); await ready('missing/'+id);
      assert.ok((await page.locator('#details').textContent()).includes('未进入'));
      assert.equal(await page.locator('#raw').textContent(),'无');
    }
    const obj=transfer?'lead':'copper';
    for (const term of (transfer?['PbI2','lead(II) iodide']:['CuSO4·5H2O','copper(II) sulfate pentahydrate'])) {
      await page.fill('#find',term); assert.equal(await page.locator('#item option').count(),6);
      await page.waitForFunction(prefix=>document.getElementById('fig').dataset.ready?.startsWith(prefix+'/'),obj);
    }
    await page.fill('#find','unmatched-193'); await ready('empty'); assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:view.n,checked:answers.size,old:panel.filter(q=>q.reuse).length,missing:view.missing.length,empty:true,errors}));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
