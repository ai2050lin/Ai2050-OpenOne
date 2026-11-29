const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function verify() {
  const folder = path.resolve(process.argv[2]);
  const read = name => fs.readFile(path.join(folder, name), 'utf8');
  const view = JSON.parse(await read('view-check.json'));
  const profile = process.argv[3] ? JSON.parse(await read(process.argv[3])) : {
    count:116, positions:['产品栏末','球号栏末','问题末','回答前'],
    searches:[['台球 4 号',8],['pool ball 15',8],['Aramith Tournament TV Pro-Cup',30]]
  };
  const rows = async name => new Map((await read(name)).trim().split(/\r?\n/).map(line => {
    const row = JSON.parse(line);
    return [row.case_id, row];
  }));
  const questions = await rows('questions.jsonl');
  const answers = await rows('native-answers.jsonl');
  assert.equal(view.checks.length, profile.count);
  assert.equal(questions.size,profile.count);
  assert.equal(answers.size,profile.count);
  process.env.TMP = process.env.TEMP = path.join(folder, 'browser-tmp');
  await fs.mkdir(process.env.TMP, {recursive: true});
  const browser = await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page = await browser.newPage(), errors=[];
    page.on('pageerror', error => errors.push(String(error)));
    const ready = key => page.waitForFunction(k => document.getElementById('fig').dataset.ready === k, key);
    await page.goto(pathToFileURL(path.join(folder,view.page)).href+'#'+encodeURIComponent(view.checks[0].id));
    await ready(view.checks[0].id+'/3/embed');
    const fig = page.locator('#fig');
    for (const [index,c] of view.checks.entries()) {
      await page.evaluate(([i,p,f]) => {
        document.querySelector('#item').value = String(i);
        document.querySelector('#pos').selectedIndex = p;
        document.querySelector('#field').value = f;
        document.querySelector('#item').dispatchEvent(new Event('change'));
      },[index,c.position,c.field]);
      await ready([c.id,c.position,c.field].join('/'));
      const q = questions.get(c.id), info = await page.locator('#details').textContent();
      assert.ok(info.includes(q.prompt) && info.includes(JSON.stringify(answers.get(c.id).output)));
      assert.deepEqual(await page.locator('#pos option').allTextContents(),profile.positions);
      assert.equal(q.input_ids[q.sites[c.position]],c.token);
      assert.deepEqual(await fig.evaluate(e => [e.data[0].z.length,e.data[0].marker.cmin,e.data[0].marker.cmax]),[5120,-view.scale,view.scale]);
      await fig.evaluate((e,index) => e.emit('plotly_click',{points:[{pointNumber:index}]}),c.coordinate);
      assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()),c);
    }
    for(const [term,count] of profile.searches) {
      await page.fill('#find',term);
      assert.equal(await page.locator('#item option').count(),count);
    }
    const key = await page.locator('#item').inputValue();
    await page.selectOption('#field','gate');
    await ready('gate/'+view.checks[Number(key)].id);
    assert.equal(await page.locator('#raw').textContent(),'无');
    assert.match(await page.locator('#details').textContent(),/未采集/);
    await page.fill('#find','does-not-exist-918415');
    await ready('empty');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({checked:profile.count,lockedScale:true,lookup:true,missing:true,errors}));
  } finally {
    await browser.close();
  }
}
verify().catch(error => {console.error(error);process.exitCode=1;});
