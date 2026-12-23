/**
 * AI2050 客户端 Electron 主进程
 * ────────────────────────────────────────────────────────────────
 * 职责：
 *   1) 读取用户配置的服务器地址（默认 https://server.ai2050.com）
 *   2) 在页面加载前把地址注入 window.__AI2050__（前端 src/config.js 的唯一读取入口）
 *   3) 首启（无配置）询问服务器地址，持久化到 userData/config.json
 *
 * 纪律：服务器地址来自用户显式配置；连不上时界面显示「未接入」空态，不伪造数据。
 */
'use strict';

const { app, BrowserWindow, Menu, dialog, ipcMain, safeStorage, shell } = require('electron');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');
const http = require('http');
const https = require('https');
const { createHash } = require('node:crypto');
const { fileURLToPath } = require('node:url');
const { NodeSupervisor } = require('./nodeSupervisor');
const { RuntimeInstaller, readRuntime } = require('./runtimeInstaller');
const { AiAssistant } = require('./aiAssistant');
const { checkWrite, checkedDir, storageDir, StorageBlocked } = require('./storagePolicy');

const DEFAULT_SERVER = 'https://server.ai2050.com';
const legacyConfig = path.join(app.getPath('userData'), 'config.json');
const CONFIG_FILE = () => path.join(app.getPath('userData'), 'config.json');

function readSavedConfig() {
  const active = CONFIG_FILE();
  try {
    const config = JSON.parse(fs.readFileSync(fs.existsSync(active) ? active : legacyConfig, 'utf8'));
    return config && typeof config === 'object' && !Array.isArray(config) ? config : {};
  } catch {
    return {};
  }
}

function notifyStorage(error) {
  dialog.showErrorBox('AI2050 磁盘检查', String(error.message || error));
}

function configureStorage() {
  if (process.platform !== 'win32') return;
  const profile = checkedDir(storageDir('client', 'profile'), 0, '桌面配置');
  app.setPath('userData', profile);
  app.setPath('sessionData', checkedDir(storageDir('client', 'session'), 0, '桌面会话及离线数据'));
  app.setPath('crashDumps', checkedDir(storageDir('client', 'crash-dumps'), 0, '桌面崩溃日志'));
  const temporary = checkedDir(storageDir('scratch', 'desktop'), 0, '桌面临时数据');
  app.setPath('temp', temporary);
  const hf = checkedDir(storageDir('reusable', 'huggingface'), 0, '模型复用缓存');
  Object.assign(process.env, {
    TEMP: temporary, TMP: temporary, TMPDIR: temporary, PYTHONDONTWRITEBYTECODE: '1',
    HF_HOME: hf, HF_HUB_CACHE: checkWrite(path.join(hf, 'hub'), 0, '模型复用缓存'),
    HF_MODULES_CACHE: checkWrite(path.join(hf, 'modules'), 0, '模型复用缓存'),
    TORCH_HOME: checkWrite(storageDir('reusable', 'torch'), 0, '模型复用缓存'),
  });
  delete process.env.TRANSFORMERS_CACHE;
  app.setAppLogsPath(checkedDir(storageDir('client', 'logs'), 0, '桌面日志'));
}

/* ── 配置读写 ─────────────────────────────────────────────── */
function readConfig() {
  const cfg = readSavedConfig();
  /* 沙盒联调：AI2050_CLIENT_SERVER 直接指定中心，不读写用户配置里的服务器 */
  if (process.env.AI2050_CLIENT_SERVER) {
    return { ...cfg, server: normalizeServer(process.env.AI2050_CLIENT_SERVER), verified: true };
  }
  if (typeof cfg.server === 'string' && cfg.server.trim()) return cfg;
  return null;
}

function writeConfig(cfg) {
  if (process.env.AI2050_CLIENT_SERVER) {
    const saved = readSavedConfig();
    cfg = { ...cfg, server: saved.server, verified: saved.verified };     // 环境变量指定的中心不写进用户配置
    if (!cfg.server) delete cfg.server;
  }
  const content = JSON.stringify(cfg, null, 2);
  const file = checkWrite(CONFIG_FILE(), Buffer.byteLength(content), '桌面配置');
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, content, 'utf8');
}

const LOCAL_HOSTS = /^(localhost|127\.0\.0\.1|\[::1\]|::1)(:\d+)?$/i;

function normalizeServer(input) {
  let s = String(input || '').trim();
  if (!s) return null;
  if (!/^https?:\/\//i.test(s)) s = 'http://' + s;
  // 安全：登录等请求会把账号密码 POST 到这个地址。非本机地址一律强制 HTTPS，
  // 防止"自定义服务器"被诱导填成攻击者的 http 主机（client_architecture_review P0-3）。
  // 本机开发例外：localhost / 127.0.0.1 / ::1 允许 http。
  try {
    const u = new URL(s);
    if (u.protocol === 'http:' && !LOCAL_HOSTS.test(u.hostname)) {
      u.protocol = 'https:';
      s = u.toString().replace(/\/+$/, '') || s;
    }
  } catch { /* 非法地址交给 probe 判不可达 */ }
  return s.replace(/\/+$/, '');
}

/** 探测可达性：GET {server}/api/health（开放平台中心）或旧版 /health，8s 超时。返回 {ok, status} */
function probe(server, timeoutMs = 8000) {
  return new Promise(resolve => {
    let settled = false;
    const done = r => {
      if (settled) return;
      settled = true;
      resolve(r);
    };
    try {
      const mod = server.startsWith('https://') ? https : http;
      const req = mod.get(server + '/api/health', { timeout: timeoutMs }, res => {
        res.resume();
        if (res.statusCode === 200) { done({ ok: true, status: 200 }); return; }
        const legacy = mod.get(server + '/health', { timeout: timeoutMs }, r2 => {
          r2.resume();
          done({ ok: r2.statusCode === 200, status: r2.statusCode });
        });
        legacy.on('timeout', () => { legacy.destroy(); done({ ok: false, status: 0 }); });
        legacy.on('error', () => done({ ok: false, status: res.statusCode }));
      });
      req.on('timeout', () => { req.destroy(); done({ ok: false, status: 0 }); });
      req.on('error', () => done({ ok: false, status: 0 }));
    } catch {
      done({ ok: false, status: 0 });
    }
  });
}

/* ── 自定义地址输入（模态小窗，独立 preload 走 IPC）────────── */
let promptWindow = null;

function customServerDialog(parent, current) {
  return new Promise(resolve => {
    if (promptWindow) { promptWindow.focus(); return; }

    const w = new BrowserWindow({
      parent: parent || undefined,
      modal: !!parent,
      width: 540,
      height: 300,
      resizable: false,
      minimizable: false,
      maximizable: false,
      title: '自定义服务器地址',
      autoHideMenuBar: true,
      webPreferences: {
        preload: path.join(__dirname, 'serverPrompt.js'),
        contextIsolation: true,
        nodeIntegration: false,
      },
    });
    promptWindow = w;

    let answered = false;
    const finish = value => {
      if (answered) return;
      answered = true;
      ipcMain.removeListener('ai2050:server-submit', onSubmit);
      if (!w.isDestroyed()) w.destroy();
      promptWindow = null;
      resolve(value);
    };
    const onSubmit = (_e, value) => finish(value === null ? null : normalizeServer(value));
    ipcMain.on('ai2050:server-submit', onSubmit);

    w.on('closed', () => finish(null));
    w.loadFile(path.join(__dirname, 'serverPrompt.html'));
    w.webContents.once('did-finish-load', () => {
      w.webContents.executeJavaScript(
        'window.__setServer(' + JSON.stringify(current || DEFAULT_SERVER) + ')'
      ).catch(() => {});
    });
  });
}

/* ── 首次运行：选择服务器 ─────────────────────────────────── */
async function ensureServer(parent) {
  const existing = readConfig();
  if (existing) return existing.server;

  const choice = await dialog.showMessageBox(parent || undefined, {
    type: 'question',
    title: 'AI2050 客户端 — 连接研究平台',
    message: '选择要连接的研究平台服务器',
    detail:
      '默认服务器：' + DEFAULT_SERVER + '\n\n' +
      '• 使用默认服务器 —— 连接到官方平台\n' +
      '• 自定义地址 —— 填写自建部署的域名或 IP\n\n' +
      '地址保存在本机，可随时通过「文件 → 切换服务器」修改。',
    buttons: ['使用默认服务器', '自定义地址…', '退出'],
    defaultId: 0,
    cancelId: 2,
    noLink: true,
  }).then(r => r.response);

  if (choice === 2) return null;
  const picked = choice === 0 ? DEFAULT_SERVER : await customServerDialog(parent, '');
  const server = normalizeServer(picked);
  if (!server) return null;

  const p = await probe(server);
  writeConfig({ server, verified: p.ok, verifiedAt: new Date().toISOString() });

  if (!p.ok) {
    await dialog.showMessageBox(parent || undefined, {
      type: 'warning',
      title: 'AI2050 客户端',
      message: '暂时连不上该服务器',
      detail:
        '已保存地址：' + server + '\n\n' +
        '客户端仍会启动。可以离线浏览随版本附带的结构图谱和词表，以及已下载的数据。\n' +
        '请检查网络或地址是否正确，稍后可通过「文件 → 切换服务器」修改。',
      buttons: ['继续'],
    });
  }
  return server;
}

/* ── 主窗口 ───────────────────────────────────────────────── */
let mainWindow = null;

function createWindow(server) {
  const base = server || '';
  const win = new BrowserWindow({
    width: 1600,
    height: 980,
    minWidth: 1280,
    minHeight: 800,
    show: false,
    backgroundColor: '#f7f8fa',
    title: 'AI2050 语言机制研究平台',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      /* 服务器地址经 additionalArguments 同步传给 preload：
         preload 在页面脚本之前执行，config.js 首读即拿到（executeJavaScript 太晚）。 */
      additionalArguments: [
        '--ai2050-server=' + base,
        '--ai2050-mode=electron',
      ],
    },
  });

  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//.test(url)) shell.openExternal(url);
    return { action: 'deny' };
  });

  // 打包后 dist 在 app.asar 内；开发时指向 frontend/dist。
  // VSCode 调试（scripts/start_visualization.ps1 -Mode client）设置 AI2050_CLIENT_DEV_URL，未打包时改为加载本机 vite dev（热更新）
  const devUrl = process.env.AI2050_CLIENT_DEV_URL || '';
  if (!app.isPackaged && /^http:\/\/(localhost|127\.0\.0\.1):\d+\/?$/.test(devUrl)) win.loadURL(devUrl);
  else win.loadFile(path.join(__dirname, '..', 'dist', 'index.html'));
  win.once('ready-to-show', () => win.show());
  win.on('closed', () => { if (mainWindow === win) mainWindow = null; });

  mainWindow = win;
  return win;
}

/* ── 菜单 ─────────────────────────────────────────────────── */
function buildMenu() {
  const template = [
    {
      label: '文件',
      submenu: [
        {
          label: '切换服务器…',
          click: async () => {
            const cur = (readConfig() || {}).server || '';
            const custom = await customServerDialog(mainWindow, cur);
            if (!custom) return;
            const p = await probe(custom);
            writeConfig({ server: custom, verified: p.ok, verifiedAt: new Date().toISOString() });
            await dialog.showMessageBox(mainWindow, {
              type: p.ok ? 'info' : 'warning',
              message: p.ok ? '服务器已切换' : '地址已保存，但暂时连不上',
              detail: (p.ok ? custom + '\n\n正在重新加载界面…'
                          : custom + '\n\n界面会显示「未接入」空态，请检查地址或网络。'),
            });
            nodeSup.stop().then(() => nodeSup.start(custom));
            const previous = mainWindow;
            createWindow(custom);
            if (previous && !previous.isDestroyed()) previous.close();
          },
        },
        { type: 'separator' },
        { label: '重新加载界面', accelerator: 'CmdOrCtrl+R', click: () => mainWindow && mainWindow.reload() },
        { type: 'separator' },
        { role: 'quit', label: '退出' },
      ],
    },
    {
      label: '视图',
      submenu: [
        { role: 'resetZoom', label: '实际大小' },
        { role: 'zoomIn', label: '放大' },
        { role: 'zoomOut', label: '缩小' },
        { type: 'separator' },
        { role: 'togglefullscreen', label: '全屏' },
        { role: 'toggleDevTools', label: '开发者工具' },
      ],
    },
    {
      label: '帮助',
      submenu: [
        {
          label: '在浏览器中打开服务器',
          click: () => shell.openExternal((readConfig() || {}).server || DEFAULT_SERVER),
        },
        { type: 'separator' },
        {
          label: '关于 AI2050',
          click: () => {
            const cfg = readConfig() || {};
            dialog.showMessageBox(mainWindow, {
              type: 'info',
              message: 'AI2050 语言机制研究平台',
              detail:
                '客户端版本：' + app.getVersion() + '\n' +
                '服务器：' + (cfg.server || '未配置') + '\n' +
                '连通性：' + (cfg.verified ? '已验证' : '未验证或失败') + '\n\n' +
                '模型和已发布归档由所连中心提供。断网时可查看上次同步的公开资料。\n' +
                '没有匹配的读数时，面板会说明缺测原因。',
            });
          },
        },
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

/* ── 本机实时前向服务自动拉起 ─────────────────────────────── */
/* 「空间 · 实时分析」要跑真实前向，与客户端连哪个中心无关——只要本机有模型权重就能算。
   无条件探测 127.0.0.1:5002（live-only 轻量前向服务，秒级就绪）；没起且本机有仓库环境
   （.venv + server/live_only_app.py）就拉起，日志 tempdata/live_only.log。
   安装版（打包后没有仓库环境）静默跳过。完整中心 :5001 的拉起由 maybeStartLocalCenter 单独负责。 */
function ensureLiveOnly() {
  try {
    if (app.isPackaged) return;
    const repo = path.resolve(__dirname, '..', '..');
    const py = path.join(repo, '.venv', 'Scripts', 'python.exe');
    const entry = path.join(repo, 'server', 'live_only_app.py');
    if (!fs.existsSync(py) || !fs.existsSync(entry)) return;
    const hasLive = url => new Promise(resolve => {
      const req = http.get(url + '/api/live/status', { timeout: 2000 }, res => {
        let body = '';
        res.on('data', c => { body += c; });
        res.on('end', () => {
          try { const d = JSON.parse(body); resolve(d.schema === 'live_status.v1'); }
          catch { resolve(false); }
        });
      });
      req.on('timeout', () => { req.destroy(); resolve(false); });
      req.on('error', () => resolve(false));
    });
    void (async () => {
      if (await hasLive('http://127.0.0.1:5001')) return;   // 完整中心已有前向能力，不必另起
      if (await hasLive('http://127.0.0.1:5002')) return;   // live-only 已在跑
      try {
        const logfile = checkWrite(path.join(app.getPath('logs'), 'live_only.log'), 0, '实时服务日志');
        const out = fs.openSync(logfile, 'a');
        const child = spawn(py, [entry], {
          cwd: repo,
          env: { ...process.env, AI2050_HOST: '127.0.0.1', AI2050_PORT: '5002' },
          stdio: ['ignore', out, out],
        });
        fs.closeSync(out);
        console.log(`[client] 已自动拉起本机实时前向服务 :5002 (pid ${child.pid})，日志 ${logfile}`);
      } catch (e) { console.log('[client] 拉起实时前向服务失败:', e.message); }
    })();
  } catch { /* 环境缺失——忽略，保持原行为 */ }
}

/* ── 本机中心自动拉起 ─────────────────────────────────────── */
/* 「空间 · 实时分析」（真实前向）需要带模型权重的中心。用户连的是本机地址、
   而 :5001 没起时，用仓库自带的 .venv 拉起 server/server.py（全程本机、不联网）。
   非本机地址、打包安装版（没有仓库环境）则静默跳过，保持原行为。 */
function maybeStartLocalCenter(server) {
  try {
    const u = new URL(server);
    if (!['localhost', '127.0.0.1'].includes(u.hostname)) return;
    if (app.isPackaged) return;                       // 安装版没有仓库环境
    const repo = path.resolve(__dirname, '..', '..');
    const py = path.join(repo, '.venv', 'Scripts', 'python.exe');
    const entry = path.join(repo, 'server', 'server.py');
    if (!fs.existsSync(py) || !fs.existsSync(entry)) return;
    const port = u.port || '5001';
    const req = http.get(`http://127.0.0.1:${port}/api/v1/health`, { timeout: 1500 }, res => { res.resume(); });
    req.on('error', () => {
      try {
        const logfile = checkWrite(path.join(app.getPath('logs'), 'center_auto.log'), 0, '本机中心日志');
        const out = fs.openSync(logfile, 'a');
        const child = spawn(py, [entry], {
          cwd: repo,
          env: { ...process.env, AI2050_HOST: '127.0.0.1', AI2050_PORT: port },
          stdio: ['ignore', out, out],
        });
        fs.closeSync(out);
        console.log(`[client] 本机中心未运行，已自动拉起 (pid ${child.pid})，日志 ${logfile}`);
      } catch (e) { console.log('[client] 自动拉起本机中心失败:', e.message); }
    });
  } catch { /* server 不是合法 URL——忽略，保持原行为 */ }
}

/* ── 生命周期 ─────────────────────────────────────────────── */
let storageError;
try {
  configureStorage();
} catch (error) {
  storageError = error;
  notifyStorage(error);
}
if (storageError) {
  app.exit(1);
} else if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (!mainWindow) return;
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.focus();
  });

  app.whenReady().then(async () => {
    const server = await ensureServer(null);
    if (!server) { app.quit(); return; }
    maybeStartLocalCenter(server);
    ensureLiveOnly();                 // 与所连中心无关：本机有权重就能跑实时分析
    buildMenu();
    createWindow(server);
    await nodeSup.start(server);
    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) {
        createWindow((readConfig() || {}).server || DEFAULT_SERVER);
      }
    });
  }).catch(error => {
    if (error instanceof StorageBlocked) notifyStorage(error);
    else console.error(error);
    app.quit();
  });

  app.on('window-all-closed', () => { if (process.platform !== 'darwin') app.quit(); });

  /* 退出前关掉自己启动的本机节点服务（运行中的任务被结束，中心在租约到期后重派） */
  let nodeStopped = false;
  app.on('before-quit', e => {
    if (nodeStopped) return;
    e.preventDefault();
    nodeStopped = true;
    nodeSup.stop().finally(() => app.quit());
  });
}

ipcMain.handle('ai2050:get-server', () => (readConfig() || {}).server || DEFAULT_SERVER);
const firstRecordRoot = path.resolve(__dirname, '..', '..');
ipcMain.handle('ai2050:color-atlas', async (event,key) => {
  if (app.isPackaged || !mainWindow || event.sender !== mainWindow.webContents ||
      !event.senderFrame || event.senderFrame.parent) return null;
  const url = new URL(event.senderFrame.url);
  if (url.protocol !== 'file:' || fileURLToPath(url) !== path.join(__dirname,'..','dist','index.html')) return null;
  try {
    const bytes = await require('./colorAtlas.cjs').readAtlas(firstRecordRoot,key);
    return new Uint8Array(bytes);
  } catch { return null; }
});
const firstRecordOutput = path.join(firstRecordRoot, 'tests', 'glm5', 'result', 'clt_first_record_path_v1');
const firstRecordPython = path.join(firstRecordRoot, '.venv', 'Scripts', 'python.exe');
const firstRecordEntry = path.join(firstRecordRoot, 'tests', 'glm5', 'clt_first_record_desktop.py');
let firstRecordChild = null;

function firstRecordAccess(event) {
  if (!mainWindow || event.sender !== mainWindow.webContents || !event.senderFrame || event.senderFrame.parent) {
    throw new Error('只能从研究客户端的主窗口运行首行实验。');
  }
  const source = new URL(event.senderFrame.url);
  const devOrigin = /^http:\/\/(localhost|127\.0\.0\.1):\d+\/?$/.test(process.env.AI2050_CLIENT_DEV_URL || '')
    ? new URL(process.env.AI2050_CLIENT_DEV_URL).origin : '';
  const localPage = ['localhost', '127.0.0.1'].includes(source.hostname)
    && source.protocol === 'http:' && source.origin === devOrigin
    && ['/', '/workbench', '/atlas'].includes(source.pathname);
  if (app.isPackaged || !localPage || !fs.existsSync(firstRecordPython) || !fs.existsSync(firstRecordEntry)) {
    return '首行实验需要打开含冻结材料和 Python 环境的本机项目客户端。';
  }
  if ((readConfig() || {}).server !== DEFAULT_SERVER) {
    return '请先将研究客户端连接到正式中心。';
  }
  return '';
}

ipcMain.handle('ai2050:first-record-archive-status', event => {
  const unavailable = firstRecordAccess(event);
  if (unavailable) return { stage: 'unavailable', message: unavailable };
  const marker = path.join(firstRecordOutput, 'desktop-archive.json');
  let status = { stage: 'ready' };
  try {
    if (fs.statSync(marker).size <= 32768) status = JSON.parse(fs.readFileSync(marker, 'utf8'));
  } catch (err) {
    if (err.code !== 'ENOENT') return { stage: 'failed', message: '本机归档状态读取失败。' };
  }
  return { ...status, working: firstRecordChild !== null };
});

ipcMain.handle('ai2050:first-record-archive-start', (event, session) => {
  const unavailable = firstRecordAccess(event);
  if (unavailable) return { accepted: false, message: unavailable };
  if (firstRecordChild) return { accepted: false, message: '首行实验正在运行。' };
  if (typeof session !== 'string' || !/^[-A-Za-z0-9_.~+/=]{16,4096}$/.test(session)) {
    return { accepted: false, message: '请使用正式中心管理员账户登录。' };
  }
  let log;
  try {
    checkedDir(firstRecordOutput, 12 * 2 ** 30, '首行实验预算');
    log = fs.openSync(checkWrite(path.join(firstRecordOutput, 'desktop-workflow.log'), 2 ** 20, '首行归档日志'), 'a');
    const child = spawn(firstRecordPython, ['-B', '-X', 'utf8', '-u', firstRecordEntry], {
      cwd: firstRecordRoot, windowsHide: true, stdio: ['pipe', log, log],
    });
    firstRecordChild = child;
    const clear = () => { if (firstRecordChild === child) firstRecordChild = null; };
    child.once('error', clear);
    child.once('exit', clear);
    // This is the only handoff of the existing bearer to the fixed worker.
    child.stdin.on('error', () => {});
    child.stdin.end(session + '\n', 'ascii');
    return { accepted: true };
  } catch (error) {
    return { accepted: false, message: error instanceof StorageBlocked ? error.message : '无法启动本机正式归档流程。' };
  } finally {
    if (log !== undefined) fs.closeSync(log);
  }
});

ipcMain.handle('ai2050:cache-check', (_e, { bytes, interactive } = {}) => {
  try {
    checkWrite(app.getPath('sessionData'), bytes, '离线数据缓存');
    return { ok: true };
  } catch (error) {
    if (interactive && error instanceof StorageBlocked) notifyStorage(error);
    return { ok: false, error: String(error.message || error) };
  }
});

ipcMain.handle('ai2050:save-case-results', async (event, { bytes, sha } = {}) => {
  if (!mainWindow || event.sender !== mainWindow.webContents || !event.senderFrame || event.senderFrame.parent) {
    throw new Error('请从客户端的测试详情保存逐题结果。');
  }
  const source = new URL(event.senderFrame.url);
  const localApp = source.protocol === 'file:' &&
    fileURLToPath(source) === path.join(__dirname, '..', 'dist', 'index.html');
  const dev = process.env.AI2050_CLIENT_DEV_URL || '';
  const localDev = /^http:\/\/(127\.0\.0\.1|localhost):\d+\/?$/.test(dev) && source.origin === new URL(dev).origin;
  if (!localApp && !localDev) throw new Error('当前页面无法保存项目文件。');
  if (!(bytes instanceof ArrayBuffer) || !/^[a-f0-9]{64}$/.test(sha || '')) throw new Error('产物身份无效。');
  const buffer = Buffer.from(bytes);
  if (createHash('sha256').update(buffer).digest('hex') !== sha) throw new Error('产物哈希不一致。');
  try {
    const dir = checkedDir(storageDir('client', 'case-results'), buffer.length, '逐题归档保存');
    const selected = await dialog.showSaveDialog(mainWindow, {
      title:'保存已核验的逐题结果', defaultPath:path.join(dir,sha.slice(0,12)+'-case_results.jsonl'),
      filters:[{name:'逐题结果',extensions:['jsonl']}],
    });
    if (selected.canceled || !selected.filePath) return false;
    const target = checkWrite(selected.filePath, buffer.length, '逐题归档保存');
    await fs.promises.writeFile(target, buffer, {flag:'wx'});
    return true;
  } catch (error) {
    if (error instanceof StorageBlocked) notifyStorage(error);
    if (error.code === 'EEXIST') throw new Error('该文件已存在。请选择新文件名。');
    throw error;
  }
});

/* ── 本机节点服务（贡献算力）：界面只经这几个 IPC 调用，令牌不离开主进程 ── */
const runtimeDir = () => (readConfig() || {}).runtimeDir || path.join(app.getPath('userData'), 'runtime');
const lockFile = [path.join(process.resourcesPath || '', 'node', 'runtime', 'requirements-win-cu130.lock'),
  path.join(__dirname, '..', '..', 'deploy', 'runtime', 'requirements-win-cu130.lock')].find(p => fs.existsSync(p));
const nodeSup = new NodeSupervisor({
  app, readConfig, writeConfig, onStorageBlocked: notifyStorage,
  runtimePython: () => (readRuntime(runtimeDir()) || {}).python || '',
  onChange: info => { if (mainWindow && !mainWindow.isDestroyed()) mainWindow.webContents.send('ai2050:node-info', info); },
});
ipcMain.handle('ai2050:node-info', () => nodeSup.info());
ipcMain.handle('ai2050:node-request', (_e, req) => nodeSup.request(req && req.method, req && req.path, req && req.body));
ipcMain.handle('ai2050:node-restart', () => nodeSup.restart());
ipcMain.handle('ai2050:node-pick-python', async () => {
  const r = await dialog.showOpenDialog(mainWindow, {
    title: '选择运行任务的 Python（需要 torch 与 transformers）',
    properties: ['openFile'],
    filters: process.platform === 'win32' ? [{ name: 'python.exe', extensions: ['exe'] }] : [],
  });
  if (r.canceled || !r.filePaths[0]) return nodeSup.info();
  await nodeSup.setPython(r.filePaths[0]);
  return nodeSup.start();
});

/* ── 计算组件（Python + torch + transformers）：主进程安装，不需要系统里已有 Python ── */
const runtime = new RuntimeInstaller({
  dir: runtimeDir, lockFile, checkWrite, onStorageBlocked: notifyStorage,
  onChange: info => { if (mainWindow && !mainWindow.isDestroyed()) mainWindow.webContents.send('ai2050:runtime-info', info); },
});
ipcMain.handle('ai2050:runtime-info', () => runtime.info());
ipcMain.handle('ai2050:runtime-install', async (_e, req) => {
  const info = await runtime.install({ mirror: req && req.mirror });
  // 装好后：用户没有手动指定 Python 时，节点服务改用新环境
  if (info.state === 'done' && !(readConfig() || {}).nodePython && nodeSup.python !== info.installed.python) await nodeSup.restart();
  return runtime.info();
});
ipcMain.handle('ai2050:runtime-cancel', () => runtime.cancel());
ipcMain.handle('ai2050:runtime-pick-dir', async () => {
  if (runtime.state === 'running') return runtime.info();
  const r = await dialog.showOpenDialog(mainWindow, {
    title: '选择计算组件的安装目录（约 6 GB，建议放在空间大的盘）', properties: ['openDirectory', 'createDirectory'],
  });
  if (!r.canceled && r.filePaths[0]) {
    try {
      const dir = checkWrite(path.join(r.filePaths[0], 'ai2050-runtime'), 0, '计算组件');
      writeConfig({ ...(readConfig() || {}), runtimeDir: dir });
    } catch (error) {
      if (!(error instanceof StorageBlocked)) throw error;
      notifyStorage(error);
    }
  }
  return runtime.info();
});
ipcMain.handle('ai2050:node-pick-models-dir', async () => {
  const r = await dialog.showOpenDialog(mainWindow, { title: '选择模型下载目录（每个模型 1–30 GB）', properties: ['openDirectory', 'createDirectory'] });
  if (r.canceled || !r.filePaths[0]) return '';
  try {
    return checkWrite(r.filePaths[0], 0, '模型下载');
  } catch (error) {
    if (!(error instanceof StorageBlocked)) throw error;
    notifyStorage(error);
    return '';
  }
});

/* ── AI 助手（ai_assist.v1）：模型配置与 API Key 只在主进程；页面只发问题与上下文，Key 不进页面 ── */
const ai = new AiAssistant({ dir: () => app.getPath('userData'), cipher: safeStorage });
const aiCall = fn => async (_e, arg) => {
  try { return { ok: true, data: await fn(arg || {}, _e) }; } catch (err) { return { ok: false, error: String(err && err.message || err) }; }
};
ipcMain.handle('ai2050:ai-config', aiCall(() => ai.publicConfig()));
ipcMain.handle('ai2050:ai-save', aiCall(a => ai.saveProfile(a)));
ipcMain.handle('ai2050:ai-remove', aiCall(a => ai.removeProfile(String(a.id || ''))));
ipcMain.handle('ai2050:ai-settings', aiCall(a => ai.setSettings(a)));
ipcMain.handle('ai2050:ai-test', aiCall(a => ai.test(a.id ? String(a.id) : '')));
ipcMain.handle('ai2050:ai-chat', aiCall((a, e) => ai.chat(a, ev => { if (!e.sender.isDestroyed()) e.sender.send('ai2050:ai-event', ev); })));
ipcMain.handle('ai2050:ai-cancel', aiCall(a => ai.cancel(String(a.id || ''))));
ipcMain.handle('ai2050:ai-open-logs', aiCall(async () => { fs.mkdirSync(ai.logDir, { recursive: true }); return shell.openPath(ai.logDir); }));
