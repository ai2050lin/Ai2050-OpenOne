const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const [directory, origin] = process.argv.slice(2);
  const records = JSON.parse(await fs.readFile(path.join(directory, 'cards.json'), 'utf8'));
  const browser = await chromium.launch({headless:true,
    executablePath: process.env.AI2050_CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--disable-background-networking']});
  try {
    const page = await browser.newPage({extraHTTPHeaders:{'X-Admin-Token':process.env.AI2050_DIST_ADMIN_TOKEN}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('response', response => {
      if (response.url().includes('/replay?') && !response.ok()) {
        errors.push(`replay ${response.status()}`);
      }
    });
    await page.goto(`${origin}/live?review=1`);
    await page.getByText('内部验收', {exact:true}).waitFor();
    for (const card of records) {
      const item = page.locator('#tasks .item').filter({hasText:card.task_id});
      assert.ok((await item.textContent()).includes(card.conclusion));
      const [readback] = await Promise.all([
        page.waitForResponse(response => response.url().endsWith(card.replay_url), {timeout:10000}),
        item.getByRole('button',{name:'查看同题 3D 回放'}).click(),
      ]);
      assert.equal(readback.status(), 200, await readback.text());
      const frame = page.frameLocator('#replay[open] iframe[title="原题 3D 回放"]');
      await frame.locator('#identity').filter({hasText:card.case_id}).waitFor({timeout:10000});
      assert.match(await frame.locator('#identity').textContent(), new RegExp(card.origin_run));
      assert.ok((await frame.locator('#identity').textContent()).includes(card.case_id));
      assert.equal(await frame.locator('#scene circle').count(), card.raw_points.length);
      assert.deepEqual(await frame.locator('#points button').allTextContents(), card.raw_points.map(p => String(p.value)));
      for (const [index, point] of card.raw_points.entries()) {
        await frame.locator('#points button').nth(index).click();
        const selected = await frame.locator('#selection').textContent();
        assert.ok(selected.includes(`位置 ${point.position} · token ${point.token_id} · B${point.layer}`));
        assert.ok(selected.endsWith(`· ${point.value}`));
      }
      await frame.locator('#scene').scrollIntoViewIfNeeded();
      const scene = await frame.locator('#scene').boundingBox();
      const before = await frame.locator('#scene line').first().getAttribute('x2');
      await page.mouse.move(scene.x + scene.width / 2, scene.y + scene.height / 3);
      await page.mouse.down();
      await page.mouse.move(scene.x + scene.width / 2 + 60, scene.y + scene.height / 3 + 20);
      await page.mouse.up();
      assert.notEqual(await frame.locator('#scene line').first().getAttribute('x2'), before);
      assert.match(await frame.locator('#missing').textContent(), /缺/);
      await page.getByRole('button',{name:'关闭回放'}).click();
    }
    assert.deepEqual(errors, []);
    console.log('浏览器验收：两张卡的回执、同题 token、部件、16 个原值、旋转及缺测提示均通过。');
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
