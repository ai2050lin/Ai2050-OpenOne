const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium, request } = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

const origin = 'https://server.ai2050.com';

async function main() {
  const [directory, tokenFile] = process.argv.slice(2);
  const cards = JSON.parse(await fs.readFile(path.join(directory, 'private-cards.json'), 'utf8'));
  const token = (await fs.readFile(tokenFile, 'utf8')).replace(/^\uFEFF/, '').trim();
  assert.ok(token);
  const allowed = new Set(['/api/fleet/live/review', ...cards.map(card => card.replay_url)]);
  const api = await request.newContext({baseURL:origin, extraHTTPHeaders:{'X-Admin-Token':token}, maxRedirects:0});
  const browser = await chromium.launch({headless:true,
    executablePath:process.env.AI2050_CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--disable-background-networking', '--disable-component-update']});
  try {
    const context = await browser.newContext();
    await context.route('**/*', async route => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      const relative = url.pathname + url.search;
      if (!allowed.has(relative) || route.request().method() !== 'GET') return route.continue();
      const response = await api.get(relative, {maxRedirects:0, timeout:90000});
      if (response.status() !== 200) return route.fulfill({status:response.status(), body:'Private API refused'});
      return route.fulfill({status:200, contentType:response.headers()['content-type'], body:await response.body()});
    });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(`${origin}/live?review=1`);
    await page.getByText('内部验收', {exact:true}).waitFor({timeout:90000});
    const results = [];
    for (const card of cards) {
      const item = page.locator('#tasks .item').filter({hasText:card.task_id});
      assert.ok((await item.textContent()).includes(card.bound_receipt_sha256.slice(0, 12)));
      const [response] = await Promise.all([
        page.waitForResponse(r => r.url() === origin + card.replay_url, {timeout:90000}),
        item.getByRole('button', {name:'查看同题 3D 回放'}).click(),
      ]);
      assert.equal(response.status(), 200);
      const frame = page.frameLocator('#replay[open] iframe[title="原题 3D 回放"]');
      await frame.locator('#identity').filter({hasText:card.case_id}).waitFor();
      const identity = await frame.locator('#identity').textContent();
      assert.ok(identity.includes(card.run_id) && identity.includes(card.model_snapshot));
      assert.equal(await frame.locator('#tokens').textContent(),
        card.token_ids.map((id, position) => `${position} → ${id}`).join(' · '));
      assert.equal(await frame.locator('#scene circle').count(), card.raw_points.length);
      for (const [index, point] of card.raw_points.entries()) {
        const rows = frame.locator('#points button');
        assert.equal(await rows.nth(index).textContent(), String(point.value));
        await rows.nth(index).click();
        const label = {mlp:'MLP', residual:'残差', head:'Head'}[point.part];
        const expected = `位置 ${point.position} · token ${point.token_id} · B${point.layer} ${label} ${point.index} · ${point.measure} · ${point.value}`;
        assert.equal(await frame.locator('#selection').textContent(), expected);
      }
      assert.equal(await frame.locator('#missing').textContent(), `缺测 · ${card.missing.join(' · ')}`);
      const scene = frame.locator('#scene');
      await scene.scrollIntoViewIfNeeded();
      const box = await scene.boundingBox();
      const before = await scene.locator('line').first().getAttribute('x2');
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 3);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width / 2 + 60, box.y + box.height / 3 + 20);
      await page.mouse.up();
      assert.notEqual(await scene.locator('line').first().getAttribute('x2'), before);
      await page.getByRole('button', {name:'关闭回放'}).click();
      results.push({task_id:card.task_id, run_id:card.run_id, receipt_sha256:card.bound_receipt_sha256,
        token_count:card.token_ids.length, raw_points:card.raw_points.length, rotates:true, missing_label:true});
      console.log(`正式网页已核对 ${card.task_id}：${card.token_ids.length} 个 token，${card.raw_points.length} 个原值`);
    }
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(directory, 'browser.json'), JSON.stringify({origin, results, page_errors:0}, null, 2) + '\n');
  } finally {
    await browser.close();
    await api.dispose();
  }
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
