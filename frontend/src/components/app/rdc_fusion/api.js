/* 客户端 API 公共层（v6）：统一 API_BASE、读取（本地数据包优先，不轮询）、写操作与管理令牌。
   只读数据包模式（config.js 的 OFFLINE_CLIENT，研究工作台以外的缺省形态）：在线读取的只有站点配置，
   账号操作（/api/auth/*：登录、注销、注册、修改密码、我的节点）与数据包 / 一键包下载照常连接服务器；
   公开研究索引与按哈希读取的证据可从中心浏览，其余读取来自本机数据包与附加包。
   纪律：读取失败只返回 error，组件显示「未接入」空态，不回退演示数据。 */
import { useCallback, useEffect, useState, useSyncExternalStore } from 'react';

import { forgetWorkspaceCache, getExtraEntry, getLocal, getOnDemand, getWorkspaceCache, isOnDemand, packHint, packInfo, putOnDemand, putWorkspaceCache, storeTick, subscribe } from './dataStore.js';

import { ADMIN_LIVE, API_BASE, DESKTOP, OFFLINE_CLIENT, REMOTE_CENTER, WEB_URL } from '../../../config.js';

export { ADMIN_LIVE, API_BASE, DESKTOP, OFFLINE_CLIENT, REMOTE_CENTER, WEB_URL };

/* 离线客户端唯一在线读取的接口。 */
const ONLINE_PATHS = new Set(['/api/platform/config']);
const RESEARCH_INDEX = '/api/traces/research-space';
const isResearchArtifact = path => /^\/api\/research-library\/artifacts\/[0-9a-f]{64}$/.test(path);
const PUBLISHED_METADATA = new Set([RESEARCH_INDEX, '/api/research/mainline', '/api/research-library/workpackages', '/api/research-library/fragments']);
const isPublishedResearch = path => typeof path === 'string' && (PUBLISHED_METADATA.has(path.split('?')[0]) || path.startsWith('/api/research/mlp-tail') || path.startsWith('/api/research/qwen14-mlp') || path.startsWith('/api/research/native-mlp') || isResearchArtifact(path));
const publishedWorkspace = path => /^\/api\/research\/(?:workspace\/(?:catalog$|evidence(?:\?|$)|archives\/|resources\/|models\/)|project-status(?:\?|$))/.test(path || '');

/* 离线客户端：从本机数据包取一条；没有时抛出带 pack（应下载的附加包 id）的错误。 */
async function offlineJson(path) {
  const local = getLocal(path);
  if (local !== undefined) return local;
  const extra = await getExtraEntry(path);
  if (extra !== undefined) return extra;
  const pack = packHint(path);
  const info = packInfo();
  const error = new Error(!info.version ? '离线客户端：还没有下载数据（页面左下角「下载数据」）'
    : pack && !info.extras[pack] ? '离线客户端：这项数据在附加包里，下载后显示'
      : pack ? '离线客户端：本机的附加包版本较旧，没有这项数据，更新附加包后显示'
        : '离线客户端：已下载的数据包里没有这项数据（可在网页版查看）');
  error.pack = pack || null;                         // 没有该附加包，或本机的附加包版本较旧：都提示下载 / 更新
  error.offline = true;
  throw error;
}

let configOnce = null;             // 离线客户端：站点配置每次打开页面只读一次，各组件共用

/* 请求超时（client_architecture_review P0-5）：弱网下按钮不再永久 busy。
   与调用方的 AbortController 合并；旧内核没有 AbortSignal.any 时保持可取消、放弃超时。
   数据包下载不走这里（dataStore 自带 fetch），不受影响。 */
const REQUEST_TIMEOUT_MS = 60000;
function withTimeout(signal, timeoutMs) {
  const ms = timeoutMs ?? REQUEST_TIMEOUT_MS;
  if (!ms || typeof AbortSignal?.timeout !== 'function') return signal;
  const timer = AbortSignal.timeout(ms);
  if (!signal) return timer;
  try { return AbortSignal.any([signal, timer]); } catch { return signal; }
}

export async function getJson(path, { signal, online = false, timeoutMs, networkOnly = false } = {}) {
  if (publishedWorkspace(path)) return (await getWorkspace(path, signal)).data;
  if (networkOnly && isPublishedResearch(path)) return fetchJson(path, { signal, timeoutMs });
  if (OFFLINE_CLIENT && isPublishedResearch(path)) {
    try {
      return await fetchJson(path, { signal, timeoutMs: timeoutMs ?? 12000 });
    } catch (reason) {
      if (signal?.aborted || reason?.name === 'AbortError' || reason.status && reason.status<500) throw reason;
      return offlineJson(path).catch(missing => {
        reason.pack = missing.pack;
        throw reason;
      });
    }
  }
  // online：管理工位显式要求的实时读取（只在 ADMIN_LIVE 时生效），其余在只读数据包模式下一律读本机数据包
  if (OFFLINE_CLIENT && !(online && ADMIN_LIVE) && !ONLINE_PATHS.has(path.split('?')[0])) return offlineJson(path);
  if (OFFLINE_CLIENT && online && ADMIN_LIVE) return fetchJson(path, { signal, timeoutMs });
  if (OFFLINE_CLIENT) {
    if (!configOnce) configOnce = fetchJson(path).catch(reason => { configOnce = null; throw reason; });
    return configOnce;
  }
  return fetchJson(path, { signal, timeoutMs });
}

async function getWorkspace(path,signal) {
  try {
    const data = await fetchJson(path,{signal,timeoutMs:12000});
    if (!data || Object.keys(data).length===0) throw new Error('中心未提供此研究资料。');
    // Only explicit public endpoints use this cache. Large assets are fetched on demand.
    putWorkspaceCache(path,data).catch(()=>{});
    return {data};
  } catch (error) {
    if(signal?.aborted)throw error;
    if(error.status && error.status<500){
      await forgetWorkspaceCache(path);
      throw error;
    }
    const cached = await getWorkspaceCache(path);
    if(cached!==undefined)return {data:cached,local:true};
    throw error;
  }
}

async function fetchJson(path, { signal, timeoutMs } = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, { signal: withTimeout(signal, timeoutMs), cache: 'no-store' });
  } catch (reason) {
    if (reason?.name === 'AbortError') throw reason;
    if (reason?.name === 'TimeoutError') throw new Error(`连接超时（${Math.round((timeoutMs ?? REQUEST_TIMEOUT_MS) / 1000)} 秒无响应），请稍后重试`);
    throw new Error('中心服务暂时无法连接，请稍后重试');
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(detailText(body.detail) || `HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return body;
}

export async function postJson(path, payload, { adminToken, method = 'POST', timeoutMs } = {}) {
  if (!ADMIN_LIVE) throw new Error('网页只能浏览，不能写入；测试与管理操作请在桌面客户端（研究工作台 → 研发）进行');
  const headers = { 'Content-Type': 'application/json' };
  if (adminToken) headers['X-Admin-Token'] = adminToken;
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, { method, headers, body: JSON.stringify(payload ?? {}), signal: withTimeout(undefined, timeoutMs) });
  } catch (reason) {
    if (reason?.name === 'TimeoutError') throw new Error(`操作超时（${Math.round((timeoutMs ?? REQUEST_TIMEOUT_MS) / 1000)} 秒无响应），请稍后重试`);
    throw new Error('中心服务暂时无法连接，请稍后重试');
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(detailText(body.detail) || `HTTP ${response.status}`);
    error.status = response.status;
    error.detail = body.detail;
    throw error;
  }
  return body;
}

export function detailText(detail) {
  if (!detail) return '';
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail?.errors)) return detail.errors.join('；');
  try { return JSON.stringify(detail); } catch { return String(detail); }
}

/* 读取：优先本地数据（手动下载的数据包，见 dataStore.js），命中就不访问服务器；
   没命中时在线读取一次。不做定时轮询，需要最新数据时调用 reload()（管理类页面的「刷新」按钮）：
   reload 之后改为在线读取，不再用本地数据包里的旧值。online：管理类页面始终在线读取（冻结、派发后要马上看到变化）。
   实验响应的合并统计与规律分析体积大、不进数据包：第一次在线读取后存进本地，之后直接读本地。
   pollWhilePending：服务端返回 pending（后台计算中）时 15 秒后自动复查，直到出结果。
   离线客户端：只读本机数据包与附加包（getJson 内处理），error 时 missingPack 给出应下载的附加包 id；下载后自动重读。
   返回 {data, error, loading, reload, local, missingPack}；setState 只在异步回调中调用；切换 path 时旧数据不串用。 */
export function useApi(path, { pollWhilePending = false, online = false } = {}) {
  useSyncExternalStore(subscribe, storeTick);              // 数据包载入 / 更新后重新渲染
  const ready = packInfo().ready;
  const local = path ? getLocal(path) : undefined;
  const [state, setState] = useState({ key: null, data: null, error: '', pack: null });
  const [nonce, setNonce] = useState(0);
  const live = online && ADMIN_LIVE;                     // 管理工位的实时读取
  const workspace = publishedWorkspace(path);
  const useLocal = !live && !workspace && !isPublishedResearch(path) && (nonce === 0 || OFFLINE_CLIENT) && local !== undefined;
  const needFetch = Boolean(path) && (live || ready || workspace || isPublishedResearch(path)) && !useLocal;
  const extrasKey = OFFLINE_CLIENT && path && !ONLINE_PATHS.has(path.split('?')[0])
    ? JSON.stringify(packInfo().extras) : '';                // 附加包下载后重读（站点配置不受影响）
  useEffect(() => {
    if (!needFetch) return undefined;
    const controller = new AbortController();
    let retry = null;
    let dead = false;
    const run = () => (workspace ? getWorkspace(path,controller.signal) : getJson(path, { signal: controller.signal, online: live }).then(data=>({data})))
      .then(({data,local:cached}) => {
        if (dead) return;
        setState({ key: path, data, error: '', pack: null, local:cached });
        if (!OFFLINE_CLIENT && isOnDemand(path)) putOnDemand(path, data);
        // 服务端后台计算中（data.pending）：15 秒后自动复查，直到出结果
        if (pollWhilePending && data?.pending) retry = window.setTimeout(run, 15000);
      })
      .catch(reason => {
        if (reason?.name === 'AbortError' || dead) return;
        setState(previous => ({ key: path, data: !workspace && previous.key === path ? previous.data : null, error: String(reason.message || reason),
                                errorStatus: reason?.status ?? null, pack: reason?.pack || null }));
      });
    if (!OFFLINE_CLIENT && isOnDemand(path) && nonce === 0) {
      getOnDemand(path).then(cached => {
        if (dead) return;
        if (cached !== undefined) setState({ key: path, data: cached, error: '', pack: null });
        else run();
      });
    } else {
      run();
    }
    return () => { dead = true; controller.abort(); if (retry) window.clearTimeout(retry); };
  }, [path, nonce, pollWhilePending, needFetch, extrasKey, live, workspace]);
  const reload = useCallback(() => setNonce(value => value + 1), []);
  if (useLocal) return { data: local, error: '', loading: false, pending: false, reload, local: true, missingPack: null };
  const current = state.key === path;
  const loading = Boolean(path) && !current;
  return {
    data: current ? state.data : null,
    error: current ? state.error : '',
    errorStatus: current ? state.errorStatus ?? null : null,
    loading,
    pending: loading,          // ConfigView 等按 pending 判"读取中"：与 loading 同源，加载中不再假显"已连接"
    reload,
    local: current && Boolean(state.local),
    missingPack: current ? state.pack : null,
  };
}

/* 中心后台快照（/api/platform/snapshot/<name>）：合并全部模板、谱图等重计算端点由中心定时算好，公开页面只读快照。
   返回与 useApi 相同的形状；快照尚未算完时 loading 为 true。 */
export function useSnapshot(name) {
  const r = useApi(name ? `/api/platform/snapshot/${name}` : null);
  const pending = Boolean(r.data?.pending);
  return { data: pending ? null : (r.data?.data ?? null), error: r.error || r.data?.error || '', loading: r.loading || pending,
           computedAt: r.data?.computed_at, reload: r.reload };
}

/* 账号会话（accounts.v1）：登录后令牌存在 localStorage，再次打开客户端直接进入主界面；退出登录即清除。
   令牌只随 /api/auth/* 请求以 Authorization 头发送（普通读取不带，避免每个 GET 都触发预检）；
   管理员账号的会话同时可作为写操作的管理令牌。 */
const SESSION_CENTER = API_BASE || globalThis.location?.origin || 'local';
const SESSION_KEY = `ai2050-session:${SESSION_CENTER}`;
const USER_KEY = `ai2050-user:${SESSION_CENTER}`;
const LAST_USER_KEY = 'ai2050-last-username';

function store(op, key, value) {
  try {
    if (op === 'get') return window.localStorage.getItem(key);
    if (op === 'set') window.localStorage.setItem(key, value);
    if (op === 'del') window.localStorage.removeItem(key);
  } catch { /* 隐私模式或存储被禁用：会话只在本次打开内有效 */ }
  return null;
}
export function getSession() { return store('get', SESSION_KEY) || ''; }
export function getCachedUser() {
  try { return JSON.parse(store('get', USER_KEY) || 'null'); } catch { return null; }
}
export function getLastUsername() { return store('get', LAST_USER_KEY) || ''; }
export function setSession(token, user) {
  if (token) store('set', SESSION_KEY, token);
  if (user) {
    store('set', USER_KEY, JSON.stringify(user));
    store('set', LAST_USER_KEY, user.username);
  }
}
export function clearSession() { store('del', SESSION_KEY); store('del', USER_KEY); }

/* /api/auth/* 调用：自动带会话令牌 */
export async function authJson(path, { method = 'GET', body, rawBody, timeoutMs, redirect, signal } = {}) {
  const headers = { 'Content-Type': 'application/json' };
  const token = getSession();
  if (token) headers.Authorization = `Bearer ${token}`;
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, { method, headers, cache: 'no-store', redirect,
      signal: withTimeout(signal, timeoutMs), body: rawBody ?? (body === undefined ? undefined : JSON.stringify(body)) });
  } catch (reason) {
    if (reason?.name === 'TimeoutError') throw new Error(`操作超时（${Math.round((timeoutMs ?? REQUEST_TIMEOUT_MS) / 1000)} 秒无响应），请稍后重试`);
    const error = new Error('中心服务暂时无法连接，请稍后重试');
    error.offline = true;
    throw error;
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(detailText(data.detail) || `HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return data;
}

/* 管理令牌：手填的令牌只存在本标签页 sessionStorage（不写 cookie / localStorage，不随 URL 分享）；
   没有手填且当前登录的是管理员账号时，用账号会话代替（服务器接受管理员会话作为管理令牌）。 */
const TOKEN_KEY = 'ai2050-admin-token';
export function useAdminToken() {
  const [token, setTokenState] = useState(() => {
    try { return window.sessionStorage.getItem(TOKEN_KEY) || ''; } catch { return ''; }
  });
  const setToken = useCallback(value => {
    setTokenState(value);
    try {
      if (value) window.sessionStorage.setItem(TOKEN_KEY, value);
      else window.sessionStorage.removeItem(TOKEN_KEY);
    } catch { /* 隐私模式 */ }
  }, []);
  const user = getCachedUser();
  const effective = token || (user?.role === 'admin' ? getSession() : '');
  return [effective, setToken];
}

export function fmtNum(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  if (typeof value !== 'number') return String(value);
  if (Math.abs(value) >= 1000) return value.toLocaleString();
  return value.toFixed(digits);
}

export function fmtAgoTs(ts) {
  if (!ts) return '—';
  const diff = Date.now() / 1000 - ts;
  if (diff < 60) return '刚刚';
  if (diff < 3600) return `${Math.floor(diff / 60)} 分钟前`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} 小时前`;
  return `${Math.floor(diff / 86400)} 天前`;
}
