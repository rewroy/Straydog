// The Straydog dashboard: polls /dashboard/status and /dashboard/logs, asks /dashboard/model when the
// model's page is open and its version changed, and chats through /v1/chat/completions. Text from the
// server and the model goes into DOM text nodes, never into HTML; styles are set property by property
// (the page's policy allows no inline style).

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";

// ---- language ----

// Labels alone: what a number is, in as few words as it takes. No sentence explains a chart.
const STRINGS = {
  en: {
    connecting: "Connecting", ready: "Ready", generating: "Generating", loading: "Loading", failed: "Failed",
    offline: "Server unreachable", unauthorized: "API key required", uptime: "Uptime", apiKey: "API key", language: "Language",
    save: "Save", cancel: "Cancel",
    overview: "Overview", model: "Model", requests: "Requests", environment: "Environment", logsTab: "Log",
    decodeSpeed: "Decode speed", decodeSpeedTotal: "Decode speed ({0} active)", decode: "Decode", prefill: "Prefill", restore: "Restore", firstToken: "First token",
    tokensPerPass: "Output per pass", passes: "Passes", perSecond: "/s", tokensUnit: "tokens", speculative: "Speculative acceptance",
    lastCount: "Last {0}", twoMinutesAgo: "2 min ago", oneMinuteAgo: "1 min ago", now: "Now", lastTwoMinutes: "Last 2 min",
    running: "Running request", runningMany: "Running requests ({0})", lastRequest: "Last request", queued: "{0} waiting", noRequests: "No requests",
    newTokens: "{0} new", tokens: "{0} tokens", context: "Context", slotContext: "Context / slot", cacheReuse: "Cache reuse",
    parallelSlots: "Parallel slots", concurrencyMode: "Concurrency", pressure: "Pressure", expertKeep: "Expert keep",
    engram: "Engram", prefixCache: "Prefix cache", keepConversation: "Keep conversation", visionModel: "Vision encoder",
    streamInterrupted: "Connection closed before completion",
    resumeLive: "Conversation", resumeCheckpoint: "Checkpoint", resumeRoot: "System prompt", resumeKept: "Saved conversation", none: "None",
    kv: "K/V cache", drafter: "Drafter", prefillBatch: "Prefill batch", gemm: "GEMM precision", vram: "VRAM", hostMemory: "Host memory",
    drive: "Drive", memoryPlacement: "Memory", weights: "Weights", experts: "Experts", drafterPart: "Drafter", kvPart: "K/V",
    workPart: "Buffers", total: "Total", hardware: "GPU and host", gpu: "GPU", gpuBusy: "GPU usage", gpuTemperature: "GPU temperature",
    gpuPower: "GPU power", cpu: "CPU", memory: "Memory", disk: "Disk read", recentRequests: "Recent requests", showAll: "All {0}",
    time: "Time", prompt: "Prompt", completion: "Generated", reused: "Reused", fresh: "New", prefillRate: "Prefill tok/s",
    decodeRate: "Decode tok/s", acceptance: "Accepted", result: "Result", duration: "Duration", resumedFrom: "Resumed from",
    finishStop: "Done", finishLength: "Limit", finishTools: "Tool call", finishCancelled: "Cancelled",
    structure: "Structure", runtime: "Runtime", provider: "Provider", files: "Files", tensors: "Tensors", quantization: "Quantization",
    imageInput: "Image input", yes: "Yes", no: "No", architecture: "Architecture", layers: "Layers", layer: "Layer {0}", width: "Width",
    heads: "Heads", window: "Sliding window", expertsPerLayer: "Experts per layer", expertsUsed: "Experts used", vocabulary: "Vocabulary",
    contextLimit: "Context limit", ffn: "FFN", attention: "Attention", ffnHost: "FFN (host)", kvHost: "K/V (host)",
    layerPlacement: "Layer placement", layerExperts: "Experts by layer", placement: "Placement", uses: "Uses",
    byUse: "By use", rank: "#{0}", ffnInVram: "FFN in VRAM", layersUnit: "/ {0} layers", transfer: "Transfer", perPass: "GiB / pass",
    expertsInVram: "Experts in VRAM", gpuCompute: "GPU compute", cpuCompute: "CPU compute", perToken: "/ token", msPerToken: "ms / token",
    vramHits: "VRAM hits", driveReads: "Drive reads", itemGib: "GiB", tokenTime: "Time per token",
    gpuWait: "GPU wait", cpuExperts: "CPU experts", other: "Other", share: "Share", computedOn: "Experts computed on",
    gpuTransferred: "GPU (transferred)", swaps: "Swaps", foundInDecode: "Experts found in, decode", foundInPrefill: "Experts found in, prefill",
    countUnit: "Count", weightFormats: "Weight formats", performance: "Performance", medianOf: "Median of {0}", logScale: "log",
    freshFrom: "{0}+ new", decodeMedian: "Decode, median", firstTokenMedian: "First token, median", prefillMedian: "Prefill, median",
    contextAndSpeed: "Context and decode speed", contextTokens: "Context (tokens)", ofMedian: "Of median", all: "All", noReuse: "No reuse",
    slowFirst: "First token 1 s+", speculation: "Speculation", dspark: "DSpark", lookup: "Lookup", mtpName: "MTP", drafts: "up to {0}", on: "On", off: "Off",
    devices: "GPUs", splitMode: "Split", expertSlots: "Expert slots", hostBudget: "Host tier", sequenceState: "Sequence state",
    loadedIn: "Loaded in", vramBudget: "VRAM per GPU", residency: "Experts", fullyResident: "VRAM", partiallyResident: "VRAM + CPU",
    chat: "Chat", effort: "Reasoning", effortNone: "none", effortLow: "low", effortMedium: "medium", effortHigh: "high", effortMax: "max",
    temperature: "Temp", maxTokens: "Max", auto: "auto", clear: "Clear", send: "Send", stop: "Stop", expand: "Expand", close: "Close",
    promptPlaceholder: "Message", reasoning: "Reasoning", thinking: "Thinking", stopped: "stopped", length: "token limit", error: "Error",
    prefilling: "Prefill", gpus: "GPUs", host: "Host", settings: "Settings", logs: "Service log", filter: "Filter",
    warningsOnly: "Warnings only", follow: "Follow", busy: "Usage", power: "Power", swap: "Swap",
    diskRead: "Disk read", serverReadIo: "Straydog read I/O", os: "OS", kernel: "Kernel", cores: "Cores",
    coresValue: "{0} cores / {1} threads", loadAverage: "Load average", hostUptime: "Host uptime", cpuTemperature: "CPU temperature",
    serverProcesses: "Straydog processes", serverMemory: "Straydog process RSS total", serverCpu: "Straydog CPU", startedModel: "Model path",
    draftMax: "Drafts", stateRam: "Host memory for state", gemmMin: "GEMM from batch", address: "Address", required: "required",
    notRequired: "not required", defaultTemp: "Default temperature", defaultSeed: "Default seed", defaultEffort: "Default reasoning",
    startupTimeout: "Startup timeout", topK: "Top-k", topP: "Top-p", minP: "Min-p", presencePenalty: "Presence penalty",
    modelCard: "model card", freshSeed: "per request", pci: "PCI", fan: "Fan", clock: "Clock", powerCap: "Power limit",
    deviceMemory: "Device memory", allocated: "Straydog allocation", sensors: "Sensors",
    stageAuthenticate: "authenticating the model", stageDrafter: "authenticating the drafter", stagePrepare: "placing the model",
    stageWarm: "warming up",
  },
  ja: {
    connecting: "接続中", ready: "待機中", generating: "生成中", loading: "ロード中", failed: "停止",
    offline: "サーバーに接続できません", unauthorized: "API キーが必要です", uptime: "稼働時間", apiKey: "API キー", language: "言語",
    save: "保存", cancel: "キャンセル",
    overview: "概要", model: "モデル", requests: "リクエスト", environment: "環境", logsTab: "ログ",
    decodeSpeed: "デコード速度", decodeSpeedTotal: "デコード速度（{0} 件合計）", decode: "デコード", prefill: "プレフィル", restore: "復元", firstToken: "最初のトークン",
    tokensPerPass: "1 パスの出力", passes: "パス", perSecond: "回/秒", tokensUnit: "トークン", speculative: "投機採択",
    lastCount: "直近 {0} 件", twoMinutesAgo: "2 分前", oneMinuteAgo: "1 分前", now: "現在", lastTwoMinutes: "直近 2 分",
    running: "実行中のリクエスト", runningMany: "実行中のリクエスト（{0} 件）", lastRequest: "最後のリクエスト", queued: "待ち {0} 件", noRequests: "リクエストなし",
    newTokens: "新規 {0}", tokens: "{0} トークン", context: "コンテキスト", slotContext: "スロット上限", cacheReuse: "キャッシュの再利用",
    parallelSlots: "並列スロット", concurrencyMode: "並列方式", pressure: "メモリ圧力", expertKeep: "Expert 保持数",
    engram: "Engram", prefixCache: "プレフィックスキャッシュ", keepConversation: "会話保持", visionModel: "ビジョンエンコーダ",
    streamInterrupted: "完了前に接続が切断されました",
    resumeLive: "会話の続き", resumeCheckpoint: "チェックポイント", resumeRoot: "システムプロンプト", resumeKept: "保存した会話", none: "なし",
    kv: "K/V キャッシュ", drafter: "ドラフター", prefillBatch: "プレフィルバッチ", gemm: "GEMM 精度", vram: "VRAM", hostMemory: "ホストメモリ",
    drive: "ドライブ", memoryPlacement: "メモリの配置", weights: "重み", experts: "expert", drafterPart: "ドラフター", kvPart: "K/V",
    workPart: "作業領域", total: "合計", hardware: "GPU とホスト", gpu: "GPU", gpuBusy: "GPU 使用率", gpuTemperature: "GPU 温度",
    gpuPower: "GPU 電力", cpu: "CPU", memory: "メモリ", disk: "ディスク", recentRequests: "直近のリクエスト", showAll: "{0} 件をすべて表示",
    time: "時刻", prompt: "プロンプト", completion: "生成", reused: "再利用", fresh: "新規", prefillRate: "プレフィル tok/s",
    decodeRate: "デコード tok/s", acceptance: "投機採択", result: "結果", duration: "所要時間", resumedFrom: "再開元",
    finishStop: "完了", finishLength: "上限", finishTools: "ツール呼び出し", finishCancelled: "中断",
    structure: "構造", runtime: "実行時の設定", provider: "提供元", files: "ファイル", tensors: "テンソル", quantization: "量子化",
    imageInput: "画像入力", yes: "対応", no: "非対応", architecture: "アーキテクチャ", layers: "層", layer: "層 {0}", width: "幅",
    heads: "ヘッド", window: "SWA の範囲", expertsPerLayer: "1 層の expert", expertsUsed: "使う expert", vocabulary: "語彙",
    contextLimit: "コンテキスト上限", ffn: "FFN", attention: "Attention", ffnHost: "FFN（ホスト）", kvHost: "K/V（ホスト）",
    layerPlacement: "層の配置", layerExperts: "層ごとの expert", placement: "配置", uses: "使用回数",
    byUse: "使用頻度順", rank: "{0} 位", ffnInVram: "FFN（VRAM）", layersUnit: "/ {0} 層", transfer: "転送", perPass: "GiB / パス",
    expertsInVram: "expert（VRAM）", gpuCompute: "GPU 計算", cpuCompute: "CPU 計算", perToken: "回 / トークン", msPerToken: "ms / トークン",
    vramHits: "VRAM ヒット", driveReads: "ドライブ", itemGib: "項目（GiB）", tokenTime: "1 トークンの時間",
    gpuWait: "GPU 待ち", cpuExperts: "CPU expert", other: "その他", share: "割合", computedOn: "expert の計算場所",
    gpuTransferred: "GPU（転送）", swaps: "入れ替え", foundInDecode: "expert の取得元（デコード）", foundInPrefill: "expert の取得元（プレフィル）",
    countUnit: "回", weightFormats: "重みの形式", performance: "性能", medianOf: "直近 {0} 件の中央値", logScale: "対数目盛",
    freshFrom: "新規 {0} 以上", decodeMedian: "デコード（中央値）", firstTokenMedian: "最初のトークン（中央値）", prefillMedian: "プレフィル（中央値）",
    contextAndSpeed: "コンテキスト長とデコード速度", contextTokens: "コンテキスト（トークン）", ofMedian: "中央値比", all: "すべて", noReuse: "再利用なし",
    slowFirst: "最初のトークン 1 秒以上", speculation: "投機的デコード", dspark: "DSpark", lookup: "Lookup", mtpName: "MTP", drafts: "最大 {0}", on: "オン", off: "オフ",
    devices: "GPU", splitMode: "分割", expertSlots: "expert スロット", hostBudget: "ホスト領域", sequenceState: "系列状態",
    loadedIn: "ロード時間", vramBudget: "GPU ごとの VRAM", residency: "expert の計算", fullyResident: "GPU", partiallyResident: "GPU + CPU",
    chat: "チャット", effort: "思考", effortNone: "なし", effortLow: "低", effortMedium: "中", effortHigh: "高", effortMax: "最大",
    temperature: "温度", maxTokens: "上限", auto: "自動", clear: "消去", send: "送信", stop: "停止", expand: "拡大", close: "閉じる",
    promptPlaceholder: "メッセージ", reasoning: "思考", thinking: "思考中", stopped: "停止しました", length: "トークン上限", error: "エラー",
    prefilling: "プレフィル", gpus: "GPU", host: "ホスト", settings: "設定", logs: "サービスログ", filter: "フィルター",
    warningsOnly: "警告のみ", follow: "追従", busy: "使用率", power: "電力", swap: "スワップ",
    diskRead: "ディスク Read", serverReadIo: "Straydog Read I/O", os: "OS", kernel: "カーネル", cores: "コア",
    coresValue: "{0} コア / {1} スレッド", loadAverage: "ロードアベレージ", hostUptime: "ホスト稼働時間", cpuTemperature: "CPU 温度",
    serverProcesses: "Straydog のプロセス", serverMemory: "Straydog のプロセス RSS 合計", serverCpu: "Straydog の CPU", startedModel: "モデルのパス",
    draftMax: "ドラフト数", stateRam: "系列状態のホストメモリ", gemmMin: "GEMM 開始バッチ", address: "アドレス", required: "必要",
    notRequired: "不要", defaultTemp: "既定の温度", defaultSeed: "既定のシード", defaultEffort: "既定の思考",
    startupTimeout: "起動タイムアウト", topK: "Top-k", topP: "Top-p", minP: "Min-p", presencePenalty: "Presence penalty",
    modelCard: "モデルカード準拠", freshSeed: "リクエストごと", pci: "PCI", fan: "ファン", clock: "クロック", powerCap: "電力上限",
    deviceMemory: "デバイスメモリ", allocated: "Straydog の確保", sensors: "センサー",
    stageAuthenticate: "モデルを検証中", stageDrafter: "ドラフターを検証中", stagePrepare: "モデルを配置中",
    stageWarm: "ウォームアップ中",
  },
};
// English unless the viewer chose Japanese with the top bar's switch (kept in this browser). A link may
// name the language (`?lang=ja` or `?lang=en`, as an app that knows its own opens it): that wins, and is kept.
const LANG_STORAGE = "straydog.dashboard.lang";
let LANG = "en";
try { if (localStorage.getItem(LANG_STORAGE) === "ja") LANG = "ja"; } catch { /* storage unavailable */ }
{
  const asked = new URLSearchParams(location.search).get("lang");
  if (asked === "ja" || asked === "en") {
    LANG = asked;
    try { localStorage.setItem(LANG_STORAGE, LANG); } catch { /* storage unavailable */ }
  }
}

function t(key, ...args) {
  let text = STRINGS[LANG][key] ?? STRINGS.en[key] ?? key;
  args.forEach((arg, index) => { text = text.replace(`{${index}}`, arg); });
  return text;
}

function translatePage() {
  document.documentElement.lang = LANG;
  // (the switch names the language it switches to, in that language)
  $("lang-button").textContent = LANG === "en" ? "日本語" : "English";
  for (const element of document.querySelectorAll("[data-i18n]")) element.textContent = t(element.dataset.i18n);
  for (const element of document.querySelectorAll("[data-i18n-placeholder]")) element.placeholder = t(element.dataset.i18nPlaceholder);
  for (const element of document.querySelectorAll("[data-i18n-title]")) {
    element.title = t(element.dataset.i18nTitle);
    element.setAttribute("aria-label", element.title);
  }
}

// ---- formatting ----

const numberFormats = new Map();
function number(value, digits = 0) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (!numberFormats.has(digits)) {
    numberFormats.set(digits, new Intl.NumberFormat(LANG, { minimumFractionDigits: digits, maximumFractionDigits: digits }));
  }
  return numberFormats.get(digits).format(value);
}
const gib = (bytes, digits = 1) => number(bytes / 2 ** 30, digits);
const sizeGiB = (bytes) => Number.isFinite(bytes) ? `${gib(bytes)} GiB` : "—";
const mibRate = (bytes) => (Number.isFinite(bytes) ? bytes / 2 ** 20 : null);
const percent = (part, whole) => (whole > 0 && Number.isFinite(part) ? (100 * part) / whole : null);
const clock = (seconds) => new Date(seconds * 1000).toLocaleTimeString(LANG, { hour12: false });
const celsius = (value) => (Number.isFinite(value) ? `${number(value)}°C` : "");
const seconds = (value) => (Number.isFinite(value) ? `${number(value, value < 10 ? 2 : 1)} s` : "—");
// (a small share keeps a digit: 0.4 %, 38 %)
const share = (value) => (Number.isFinite(value) ? `${number(value, value > 0 && value < 9.95 ? 1 : 0)}%` : "—");
const sum = (values) => values.reduce((total, value) => total + (value || 0), 0);

function quantile(values, q) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const at = (sorted.length - 1) * q;
  const low = Math.floor(at);
  return sorted[low] + (sorted[Math.min(low + 1, sorted.length - 1)] - sorted[low]) * (at - low);
}
const median = (values) => quantile(values, 0.5);

function duration(value) {
  if (!Number.isFinite(value)) return "—";
  const s = Math.max(0, Math.floor(value));
  const [d, h, m] = [Math.floor(s / 86400), Math.floor((s % 86400) / 3600), Math.floor((s % 3600) / 60)];
  if (d) return `${d}d ${h}h`;
  if (h) return `${h}h ${m}m`;
  if (m) return `${m}m ${s % 60}s`;
  return `${s}s`;
}

// ---- elements ----

/// An element with its class and its children: nodes, or text; null, undefined and false are left out.
function element(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
  return node;
}

function styled(node, properties) {
  for (const [name, value] of Object.entries(properties)) node.style.setProperty(name, value);
  return node;
}

function svg(tag, attributes = {}, ...children) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

const color = (name) => `var(--${name})`;
const swatch = (name) => styled(element("i", "swatch"), { background: color(name) });
const unit = (value, text) => [value, element("small", "", ` ${text}`)];

function facts(list, rows) {
  list.replaceChildren(...rows.filter(Boolean).flatMap(([label, value, kind]) =>
    [element("dt", "", label), element("dd", kind || "", value ?? "—")]));
  return list;
}

/// A section's title, with what stands at its end.
const head = (title, ...end) => element("div", "section-head", element("h2", "", title), end.some(Boolean) && element("small", "", ...end));

/// A stacked bar of [value, colour, label]s; the rest up to `total` stays empty.
function stack(parts, total = sum(parts.map(([value]) => value))) {
  return element("div", "stack", parts.filter(([value]) => value > 0).map(([value, name, label]) => {
    const part = styled(element("span"), { width: `${percent(value, total)}%`, background: color(name) });
    if (label) part.title = label;
    return part;
  }));
}

/// Swatches with their names and, where given, their values.
const legend = (items) => element("div", "legend", items.map(([name, label, value]) =>
  element("span", "", swatch(name), label, value !== undefined && element("b", "", value))));

const tile = (label, value, after, note) => element("div", "tile", element("span", "", label), element("p", "", element("b", "", value), after && element("small", "", ` ${after}`)),
  note && element("small", "", note));

/// Build the sections (`thead`, `tbody`, optional `tfoot`) of a table without mutating an existing DOM node.
function tableParts(columns, rows, foot) {
  const line = (cells, tag) => element("tr", "", cells.map((cell, index) => {
    const item = element(index || tag === "th" ? tag : "th", columns[index][1] || "", cell ?? "—");
    if (tag === "th") item.scope = "col";
    else if (!index) item.scope = "row";
    return item;
  }));
  return [element("thead", "", line(columns.map(([title]) => title), "th")), element("tbody", "", rows.map((cells) => {
    const row = line(cells, "td");
    if (cells.current) row.className = "current";
    return row;
  })), ...(foot ? [element("tfoot", "", line(foot, "td"))] : [])];
}

/// A table of `columns` ([title, kind]) and `rows` of cells; the first cell names its row. A cell is text, nodes, or null for none.
function table(node, columns, rows, foot) {
  node.replaceChildren(...tableParts(columns, rows, foot));
  return node;
}

// What a part of the page showed last: one whose data did not change is left as it is (its hover, focus and scroll with it).
const shown = new Map();
function redraw(id, key, build) {
  const text = JSON.stringify([LANG, key]);
  if (shown.get(id) === text) return;
  shown.set(id, text);
  $(id).replaceChildren(...build().flat().filter(Boolean));
}

// ---- the speed chart ----

const WINDOW = 120;
const AXIS = 64;
// The server's samples (one a second), and how far the server's clock is ahead of this one.
const samples = [];
let lastSample = 0;
let clockOffset = 0;
const serverNow = () => Date.now() / 1000 + clockOffset;

let palette = {};
function readColors() {
  const style = getComputedStyle(document.documentElement);
  for (const name of ["decode", "prefill", "line", "muted", "strong"]) palette[name] = style.getPropertyValue(`--${name}`).trim();
  palette.font = getComputedStyle(document.body).fontFamily;
}
matchMedia("(prefers-color-scheme: light)").addEventListener("change", readColors);

/// A round step that divides `top` into at most `count` parts.
function niceStep(top, count) {
  const rough = top / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  return power * [1, 2, 5, 10].find((factor) => factor * power >= rough);
}

/// The last two minutes of one of the samples' values, moving with the clock: a line over its area, or bars.
class TimeChart {
  constructor(canvas, key, { bars = false, floor, ticks }) {
    Object.assign(this, { canvas, key, bars, floor, ticks });
    new ResizeObserver(() => this.resize()).observe(canvas);
  }

  resize() {
    this.ratio = window.devicePixelRatio || 1;
    this.canvas.width = Math.max(1, Math.round(this.canvas.clientWidth * this.ratio));
    this.canvas.height = Math.max(1, Math.round(this.canvas.clientHeight * this.ratio));
  }

  draw(now, hover) {
    const { canvas, ratio, key } = this;
    if (!canvas.offsetParent || !ratio) return;
    const context = canvas.getContext("2d");
    const [width, height] = [canvas.width - AXIS * ratio, canvas.height];
    const base = height - 0.5;
    const padTop = 8 * ratio;
    const span = Math.max(1, base - padTop);
    const start = now - WINDOW;
    const seen = samples.filter((sample) => sample.time > start - 2);
    const peak = Math.max(this.floor, ...seen.map((sample) => sample[key] || 0));
    const top = peak * 1.12;
    const x = (time) => ((time - start) / WINDOW) * width;
    const y = (value) => base - (Math.max(0, value) / top) * span;
    context.clearRect(0, 0, canvas.width, height);
    context.lineWidth = ratio;
    context.font = `${11 * ratio}px ${palette.font}`;
    context.textBaseline = "middle";

    // Horizontal grid lines and right-side axis labels (including baseline 0).
    const step = niceStep(top, this.ticks);
    const levels = [];
    for (let value = step; value < top; value += step) levels.push(value);
    if (!levels.length) levels.push(Math.max(this.floor, Math.round(peak)));
    if (this.bars && levels.length > 1) levels.splice(0, levels.length - 1);
    for (let i = 0; i < levels.length; i += 1) {
      const value = levels[i];
      const level = Math.round(y(value)) + 0.5;
      context.strokeStyle = palette.line;
      context.beginPath();
      context.moveTo(0, level);
      context.lineTo(width, level);
      context.stroke();
      context.fillStyle = palette.muted;
      context.fillText(i + 1 < levels.length ? number(value) : `${number(value)} tok/s`, width + 8 * ratio, Math.max(level, 7 * ratio));
    }
    // Subtle vertical mid-minute guide (1 min ago).
    const midX = Math.round(width / 2) + 0.5;
    context.strokeStyle = palette.line;
    context.globalAlpha = 0.5;
    context.beginPath();
    context.moveTo(midX, 0);
    context.lineTo(midX, base);
    context.stroke();
    context.globalAlpha = 1;
    // Clear baseline at 0 so waveforms and bars sit grounded rather than floating.
    context.strokeStyle = palette.strong;
    context.globalAlpha = 0.55;
    context.beginPath();
    context.moveTo(0, base);
    context.lineTo(width, base);
    context.stroke();
    context.globalAlpha = 1;
    context.fillStyle = palette.muted;
    context.fillText("0", width + 8 * ratio, base - 5 * ratio);

    context.save();
    context.beginPath();
    context.rect(0, 0, width, height);
    context.clip();
    context.fillStyle = context.strokeStyle = palette[key];
    if (this.bars) {
      const wide = Math.max(width / WINDOW - ratio, 2.5 * ratio);
      for (const sample of seen) {
        const value = sample[key] || 0;
        if (value <= 0) continue;
        const barTop = Math.min(y(value), base - 2 * ratio);
        context.globalAlpha = 0.85;
        context.fillRect(x(sample.time) - wide, barTop, wide, base - barTop);
      }
      context.globalAlpha = 1;
    } else if (seen.length) {
      // Continuous grounded series: every active pulse rises cleanly from and returns to 0.
      const points = [];
      for (let i = 0; i < seen.length; i += 1) {
        const sample = seen[i];
        const value = sample[key] || 0;
        const prev = i > 0 ? seen[i - 1] : null;
        if (prev && sample.time - prev.time > 2.5) {
          if ((prev[key] || 0) > 0) points.push([x(prev.time + 0.6), base]);
          if (value > 0) points.push([x(sample.time - 0.6), base]);
        } else if (!prev && value > 0) {
          points.push([x(sample.time - 0.6), base]);
        }
        points.push([x(sample.time), value > 0 ? y(value) : base]);
      }
      const lastSample = seen.at(-1);
      if ((lastSample[key] || 0) > 0 && now - lastSample.time > 1.5) {
        points.push([x(lastSample.time + 0.6), base]);
      }
      if (points.length > 1) {
        const grad = context.createLinearGradient(0, padTop, 0, base);
        grad.addColorStop(0, palette[key]);
        grad.addColorStop(1, "transparent");
        context.beginPath();
        context.moveTo(points[0][0], base);
        for (const [px, py] of points) context.lineTo(px, py);
        context.lineTo(points.at(-1)[0], base);
        context.closePath();
        context.fillStyle = grad;
        context.globalAlpha = 0.24;
        context.fill();
        context.globalAlpha = 1;

        // Draw crisp stroke only along segments above zero so idle baseline stays clean.
        context.strokeStyle = palette[key];
        context.lineWidth = 2 * ratio;
        context.lineJoin = "round";
        context.lineCap = "round";
        let drawing = false;
        for (let i = 1; i < points.length; i += 1) {
          const [x0, y0] = points[i - 1];
          const [x1, y1] = points[i];
          const active = y0 < base - 0.5 || y1 < base - 0.5;
          if (active) {
            if (!drawing) {
              context.beginPath();
              context.moveTo(x0, y0);
              drawing = true;
            }
            context.lineTo(x1, y1);
          } else if (drawing) {
            context.stroke();
            drawing = false;
          }
        }
        if (drawing) context.stroke();
      }
    }
    if (hover) {
      context.lineWidth = ratio;
      context.strokeStyle = palette.muted;
      context.beginPath();
      context.moveTo(x(hover.time), 0);
      context.lineTo(x(hover.time), base);
      context.stroke();
    }
    context.restore();
  }
}

const speedCharts = [
  new TimeChart($("decode-canvas"), "decode", { floor: 10, ticks: 3 }),
  new TimeChart($("prefill-canvas"), "prefill", { bars: true, floor: 500, ticks: 2 }),
];
let pointer = null;
$("speed-chart").addEventListener("pointermove", (event) => { pointer = event.clientX; });
$("speed-chart").addEventListener("pointerleave", () => { pointer = null; });

/// The sample under the pointer, and its values beside it.
function hoveredSample(now) {
  const tooltip = $("speed-tooltip");
  const box = $("speed-chart").getBoundingClientRect();
  const width = box.width - AXIS;
  const at = pointer === null ? null : (pointer - box.left) / width;
  const sample = at === null || at < 0 || at > 1 ? null : samples.reduce((best, item) => {
    const time = now - WINDOW + at * WINDOW;
    return !best || Math.abs(item.time - time) < Math.abs(best.time - time) ? item : best;
  }, null);
  tooltip.hidden = !sample;
  if (!sample) return null;
  tooltip.replaceChildren(element("b", "", clock(sample.time)),
    element("span", "", swatch("decode"), `${number(sample.decode || null, 1)} tok/s`),
    element("span", "", swatch("prefill"), `${number(sample.prefill || null)} tok/s`));
  const left = ((sample.time - now + WINDOW) / WINDOW) * width;
  styled(tooltip, { left: `${Math.max(0, Math.min(left + 10, width - tooltip.offsetWidth))}px` });
  return sample;
}

let lastFrame = 0;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
function animate(time) {
  requestAnimationFrame(animate);
  if (document.hidden || $("tab-overview").hidden || time - lastFrame < (reducedMotion.matches ? 1000 : 50)) return;
  lastFrame = time;
  const now = serverNow();
  const hover = hoveredSample(now);
  for (const chart of speedCharts) chart.draw(now, hover);
}

// ---- the API key ----

const KEY_STORAGE = "straydog.dashboard.key";
let apiKey = "";
let keyEpoch = 0;
let keyDialogAuto = false;
try { apiKey = sessionStorage.getItem(KEY_STORAGE) || ""; } catch { /* storage unavailable */ }

function authorized(headers = {}) {
  return apiKey ? { ...headers, Authorization: `Bearer ${apiKey}` } : headers;
}

/// Bounded JSON fetch helper whose timeout covers both headers and body read so a stalled body
/// never freezes poll loops indefinitely.
async function fetchJsonWithTimeout(url, options = {}, ms = 10000) {
  const timeout = new AbortController();
  const timer = setTimeout(() => timeout.abort(), ms);
  try {
    const response = await fetch(url, { ...options, signal: timeout.signal });
    const data = response.ok ? await response.json() : null;
    return { ok: response.ok, status: response.status, data };
  } finally {
    clearTimeout(timer);
  }
}

function openKeyDialog(auto = false) {
  const dialog = $("key-dialog");
  if (dialog.open) return;
  keyDialogAuto = auto;
  $("key-input").value = apiKey;
  dialog.showModal();
  $("key-input").focus();
}

$("key-button").addEventListener("click", () => openKeyDialog(false));
$("key-cancel").addEventListener("click", () => { keyDialogAuto = false; $("key-dialog").close(); });
$("key-form").addEventListener("submit", (event) => {
  event.preventDefault();
  apiKey = $("key-input").value.trim();
  keyEpoch += 1;
  keyDialogAuto = false;
  try { sessionStorage.setItem(KEY_STORAGE, apiKey); } catch { /* storage unavailable */ }
  $("key-dialog").close();
  poll();
  pollLogs();
});

// ---- tabs ----

const TABS = ["overview", "model", "requests", "environment", "logs"];
function showTab(name) {
  const tab = TABS.includes(name) ? name : "overview";
  for (const button of document.querySelectorAll(".tabs button")) {
    button.setAttribute("aria-selected", String(button.dataset.tab === tab));
  }
  for (const item of TABS) $(`tab-${item}`).hidden = item !== tab;
  if (tab === "logs" && $("log-follow").checked) $("log").scrollTop = $("log").scrollHeight;
  renderTab();
}
for (const button of document.querySelectorAll(".tabs button")) {
  button.addEventListener("click", () => { history.replaceState(null, "", `#${button.dataset.tab}`); showTab(button.dataset.tab); });
}
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

// ---- status ----

let pollTimer = 0;
let pollInFlight = false;
let pollPending = false;
let latest = null;
let serverStarted = null;

function setState(state, text, progress = null) {
  const el = $("status");
  el.dataset.state = state;
  el.title = text;
  if (state !== "failed") el.classList.remove("expanded");
  $("status-text").textContent = text;
  styled($("status-bar"), { width: progress === null ? "0" : `${progress}%` });
}
$("status").addEventListener("click", () => {
  if ($("status").dataset.state === "failed") $("status").classList.toggle("expanded");
});

async function poll() {
  clearTimeout(pollTimer);
  pollTimer = 0;
  if (pollInFlight) {
    pollPending = true;
    return;
  }
  pollInFlight = true;
  const kEpoch = keyEpoch;
  let delay = 1000;
  try {
    const response = await fetchJsonWithTimeout(`/dashboard/status?since=${lastSample}`, { headers: authorized(), cache: "no-store" });
    if (response.status === 401) {
      if (kEpoch === keyEpoch) {
        setState("unauthorized", t("unauthorized"));
        openKeyDialog(true);
      }
      delay = 5000;
    } else if (!response.ok) {
      throw new Error(String(response.status));
    } else {
      if (keyDialogAuto && $("key-dialog").open) {
        keyDialogAuto = false;
        $("key-dialog").close();
      }
      const status = response.data;
      render(status);
      if (liveList(status.engine.activity.live).length) delay = 500;
    }
  } catch {
    setState("offline", t("offline"));
    delay = 3000;
  } finally {
    pollInFlight = false;
    if (pollPending) {
      pollPending = false;
      pollTimer = setTimeout(poll, 0);
    } else {
      pollTimer = setTimeout(poll, document.hidden ? Math.max(delay, 5000) : delay);
    }
  }
}

document.addEventListener("visibilitychange", () => {
  if (!document.hidden) { poll(); pollLogs(); }
});

function stageText(progress) {
  return { authenticate: t("stageAuthenticate"), drafter: t("stageDrafter"), prepare: t("stagePrepare"), warm: t("stageWarm") }[progress.stage]
    || progress.stage || "";
}

function liveList(raw) {
  if (Array.isArray(raw)) return raw;
  return raw ? [raw] : [];
}

function primaryLive(raw) {
  const list = liveList(raw);
  return list.length ? list[0] : null;
}

function render(status) {
  const { now, server, engine, samples: fresh = [] } = status;
  // Detect server restart / profile switch so stale charts, cached /dashboard/model, logs, and selections reset cleanly.
  if (server.started !== serverStarted) {
    const restarted = serverStarted !== null;
    serverStarted = server.started;
    if (restarted) {
      samples.length = 0;
      lastSample = 0;
      model = null;
      selectedLayer = null;
      selectedRequest = null;
      effortChosen = false;
      shown.clear();
      logEpoch += 1;
      logNext = 0;
      $("log").replaceChildren();
      pollLogs();
    }
  }
  const lives = liveList(engine.activity.live);
  const live = lives[0] || null;
  clockOffset = now - Date.now() / 1000;
  for (const sample of fresh) {
    if (sample.time <= lastSample) continue;
    samples.push(sample);
    lastSample = sample.time;
  }
  while (samples.length > WINDOW + 30) samples.shift();
  latest = status;
  $("model-name").textContent = server.model_name || server.alias;
  $("model-quant").textContent = server.quantization || "";
  if (engine.state === "loading") {
    const progress = engine.progress || {};
    const done = progress.total ? percent(progress.done, progress.total) : null;
    setState("loading", [t("loading"), stageText(progress), done === null ? "" : `${number(done)}%`].filter(Boolean).join(" · "), done);
  } else if (engine.state === "failed") {
    setState("failed", `${t("failed")} · ${engine.error}`);
  } else if (live) {
    const rate = decodeNow();
    const count = lives.length > 1 ? ` (${lives.length})` : "";
    setState("busy", rate === null ? `${t("generating")}${count}` : `${t("generating")}${count} ${number(rate, 1)} tok/s`);
  } else {
    setState("ready", t("ready"));
  }
  if (!effortChosen) {
    const effortEl = $("effort");
    effortEl.value = [...effortEl.options].some((opt) => opt.value === server.reasoning_effort)
      ? server.reasoning_effort
      : "high";
  }
  $("temperature").placeholder = server.temperature == null ? t("auto") : number(server.temperature, 1);
  $("chat-open").classList.toggle("busy", Boolean(controller));
  renderTab();
}

/// Draw the open tab from the latest status.
function renderTab() {
  if (!latest) return;
  if (!$("tab-overview").hidden) renderOverview(latest);
  if (!$("tab-model").hidden) { askModel(latest.engine.overview); renderModel(latest); }
  if (!$("tab-requests").hidden) renderRequests(latest.engine);
  if (!$("tab-environment").hidden) renderEnvironment(latest);
}

/// The GPUs Straydog uses, with their sensors; before the engine reports its devices, every GPU with sensors.
function gpuList(engine, host) {
  const sensors = host?.gpus || [];
  const devices = engine.ready?.gpu?.devices || [];
  const matched = devices.map((device) => ({ device, sensor: sensors.find((sensor) => sensor.pci === device.pci) }));
  if (matched.length && (!sensors.length || matched.some((item) => item.sensor))) return matched;
  return sensors.map((sensor, index) => ({ device: devices[index] || null, sensor }));
}

// ---- what a request's numbers mean ----

/// The rate of the running reply, as the server's last sample has it.
function decodeNow() {
  const rate = samples.at(-1)?.decode;
  const lives = liveList(latest?.engine.activity.live);
  return lives.some((item) => item.tokens > 0) && rate > 0 ? rate : null;
}
// A request that generated at most one token has no decode rate.
const decodeRate = (entry) => (entry.completion_tokens > 1 ? entry.decode_tokens_per_second : null);
// A prompt's new tokens and their time; their rate only from 256 on (a few tokens' time is the request's fixed cost).
const PREFILL_RATE_TOKENS = 256;
const prefillFresh = (entry) => entry.prefill_tokens ?? Math.max(0, entry.prompt_tokens - entry.cached_tokens);
const prefillRate = (entry) => {
  const fresh = prefillFresh(entry);
  if (fresh < PREFILL_RATE_TOKENS) return null;
  return entry.prefill_seconds > 0 ? fresh / entry.prefill_seconds : entry.prefill_tokens_per_second ?? null;
};
const contextOf = (entry) => entry.prompt_tokens + entry.completion_tokens;
// Speculative acceptance: the drafts kept of the drafts verified, whichever drafters made them.
const acceptance = (entry) => (entry.drafted_tokens > 0 ? percent(entry.accepted_tokens, entry.drafted_tokens) : null);
const drafterName = (kind) => ({ dspark: t("dspark"), lookup: t("lookup"), mtp: t("mtpName"), dflash2: "DFlash2" })[kind] || kind;
// "DSpark 78% · Lookup 97%": each drafter's share of its own drafts kept in a request.
const drafterShares = (entry) => (entry.drafters || [])
  .map((drafter) => `${drafterName(drafter.kind)} ${number(percent(drafter.accepted, drafter.drafted))}%`).join(" · ");
// (the reply's time as its rate has it, where a worker does not give it)
const decodeSeconds = (entry) => entry.decode_seconds ?? (decodeRate(entry) > 0 ? entry.completion_tokens / decodeRate(entry) : 0);
const parts = (entry) => ({ restore: entry.resume_seconds || 0, prefill: entry.prefill_seconds || 0, decode: decodeSeconds(entry) || 0 });
const totalSeconds = (entry) => entry.request_seconds ?? sum(Object.values(parts(entry)));
const resumeName = (kind) => ({ live: t("resumeLive"), prefix: t("resumeRoot"), root: t("resumeRoot"), kept: t("resumeKept"), none: t("none") })[kind]
  || (kind ? t("resumeCheckpoint") : "—");
const finishName = (reason) => ({ stop: t("finishStop"), length: t("finishLength"), tool_calls: t("finishTools"), cancelled: t("finishCancelled") })[reason]
  || reason || "—";
/// What changes with every finished request.
const requestsKey = (activity) => [activity.requests, activity.failed, activity.recent.at(-1)?.time];

// What the engine runs, as its ready frame says ("" before it is ready).
function speculationLabel(ready) {
  if (!ready || (ready.speculation === undefined && ready.speculative_drafts === undefined)) return "";
  const kinds = Array.isArray(ready.speculation) ? ready.speculation
    : ready.speculative_drafts ? [{ kind: "mtp", drafts: ready.speculative_drafts }] : [];
  if (!kinds.length) return t("off");
  return kinds.map((kind) => (kind.drafts ? `${drafterName(kind.kind)} ${t("drafts", kind.drafts)}` : drafterName(kind.kind))).join(" · ");
}
const kvLabel = (placement) => [placement.host_kv ? t("hostMemory") : t("vram"), placement.kv_q8 ? "Q8_0" : ""].filter(Boolean).join(" · ");

/// A request's time as a bar of its parts.
const timeBar = (times, total) => stack(["restore", "prefill", "decode"].map((part) => [times[part], part, `${t(part)} ${seconds(times[part])}`]), total);

// ---- the overview ----

const meter = (label, value, note, filled, name) => element("div", "meter", element("div", "", element("span", "", label), element("span", "", element("b", "", value), note)),
  stack([[Math.min(filled ?? 0, 100), name]], 100));

const parallelLabel = (ready) => {
  if (!ready || ready.parallel == null) return null;
  const eff = ready.effective_parallel ?? ready.parallel;
  const slots = eff === ready.parallel ? number(ready.parallel) : `${number(eff)} / ${number(ready.parallel)}`;
  return [slots, ready.concurrency_mode].filter(Boolean).join(" · ");
};

function renderOverview({ now, server, engine, host }) {
  const { activity } = engine;
  const ready = engine.ready || {};
  const last = activity.recent.at(-1);
  const lastDecoded = [...activity.recent].reverse().find((entry) => decodeRate(entry) !== null);
  const lives = liveList(activity.live);
  const rate = decodeNow();
  $("decode-heading").textContent = lives.length > 1 ? t("decodeSpeedTotal", number(lives.length)) : t("decodeSpeed");
  $("decode-now").textContent = number(rate ?? (lastDecoded ? decodeRate(lastDecoded) : null), 1);
  $("decode-now").parentElement.dataset.live = String(rate !== null);
  const measured = activity.recent.slice(-20);
  const rates = measured.map(decodeRate).filter(Number.isFinite);
  const shown = lastDecoded || last;
  const passes = shown?.decode_passes > 0 && shown.decode_seconds > 0 ? shown.decode_passes : null;
  redraw("decode-figures", requestsKey(activity), () => [
    [t("tokensPerPass"), ...unit(number(passes && shown.completion_tokens / passes, 1), t("tokensUnit"))],
    [t("passes"), ...unit(number(passes && passes / shown.decode_seconds, 1), t("perSecond"))],
    [t("speculative"), ...unit(number(shown ? acceptance(shown) : null), "%")],
    [t("lastCount", rates.length), ...unit(rates.length ? `${number(Math.min(...rates), 1)}–${number(Math.max(...rates), 1)}` : "—", "tok/s")],
  ].map(([label, ...value]) => element("div", "", element("span", "", label), element("p", "", ...value))));
  renderCurrent(engine, ready, server, lives, last);
  renderMemory(engine, host);
  renderSensors(now, engine, host);
  $("all-requests").textContent = activity.recent.length ? t("showAll", number(activity.recent.length)) : "";
  redraw("recent-table", requestsKey(activity), () => {
    const rows = activity.recent.slice(-5).reverse().map((entry) => [clock(entry.time), number(entry.prompt_tokens),
      share(percent(entry.cached_tokens, entry.prompt_tokens)), seconds(entry.ttft_seconds), number(prefillRate(entry)), number(decodeRate(entry), 1),
      share(acceptance(entry)), number(entry.completion_tokens), finishName(entry.finish_reason)]);
    return tableParts([[t("time")], [t("prompt"), "n"], [t("reused"), "n"], [t("firstToken"), "n"], [t("prefillRate"), "n"], [t("decodeRate"), "n"],
      [t("acceptance"), "n"], [t("completion"), "n"], [t("result"), "n"]], rows);
  });
}

function renderCurrent(engine, ready, server, lives, last) {
  const live = lives[0] || null;
  const key = lives.length ? [lives, engine.queued, ready.effective_parallel, ready.pressure] : [last?.id ?? last?.time, engine.queued, engine.state, ready.effective_parallel, ready.pressure];
  redraw("current", key, () => {
    const heading = lives.length > 1 ? t("runningMany", number(lives.length)) : live ? t("running") : t("lastRequest");
    const title = head(heading, engine.queued > 0 && t("queued", number(engine.queued)));
    if (!live && !last) return [title, element("p", "empty", t("noRequests"))];
    const slotLimit = ready.slot_context ?? ready.context ?? server.context;
    const fullLimit = ready.context ?? server.context;
    const limitFor = (ctx) => (ctx > slotLimit ? fullLimit : slotLimit);
    const placement = ready.placement || {};
    const runtimeFacts = facts(element("dl", "facts"), [
      [t("parallelSlots"), parallelLabel(ready)],
      ready.pressure && ready.pressure !== "none" && [t("pressure"), ready.pressure, "warn"],
      [t("kv"), ready.placement ? kvLabel(placement) : null],
      [t("speculation"), speculationLabel(ready) || null],
      [t("prefillBatch"), number(placement.prefill_batch_size ?? server.batch_size)],
      [t("gemm"), server.gemm.toUpperCase()],
    ]);
    if (lives.length > 1) {
      const items = lives.map((item, idx) => {
        const reading = item.prefill_total > 0 && !item.tokens;
        const statusText = reading
          ? `${t("prefilling")} ${number(item.prefill_done)} / ${number(item.prefill_total)}`
          : item.tokens ? `${t("decode")} · ${t("tokens", number(item.tokens))}` : t("prefilling");
        const ctx = item.prefill_total + item.tokens;
        const limit = limitFor(ctx);
        const times = { restore: 0, prefill: Math.max(0, item.seconds - item.decode_seconds), decode: item.decode_seconds };
        return element("div", "live-item",
          element("div", "", element("span", "", `#${idx + 1} · ${statusText}`), element("b", "", seconds(item.seconds))),
          timeBar(times),
          meter(t("context"), number(ctx), ` / ${number(limit)}`, percent(ctx, limit), "strong"));
      });
      return [title, element("div", "live-list", items), runtimeFacts];
    }
    // (the running one's times: what came before its first token, and since)
    const times = live ? { restore: 0, prefill: Math.max(0, live.seconds - live.decode_seconds), decode: live.decode_seconds } : parts(last);
    const reading = live && live.prefill_total > 0 && !live.tokens;
    const notes = live
      ? { prefill: reading ? `${number(live.prefill_done)} / ${number(live.prefill_total)}` : "", decode: live.tokens ? t("tokens", number(live.tokens)) : "" }
      : { restore: resumeName(last.resumed_from), prefill: t("newTokens", number(prefillFresh(last))), decode: t("tokens", number(last.completion_tokens)) };
    const context = live ? live.prefill_total + live.tokens : contextOf(last);
    const limit = limitFor(context);
    const reused = live ? null : percent(last.cached_tokens, last.prompt_tokens);
    return [title, timeBar(times),
      element("div", "steps", ["restore", "prefill", "decode"].filter((part) => !live || part !== "restore").map((part) =>
        element("div", "", swatch(part), element("span", "", t(part), element("small", "", notes[part])), element("b", "", seconds(times[part]))))),
      meter(t("context"), number(context), ` / ${number(limit)}`, percent(context, limit), "strong"),
      reused === null ? null : meter(t("cacheReuse"), share(reused), ` ${number(last.cached_tokens)} / ${number(last.prompt_tokens)}`, reused, "strong"),
      runtimeFacts];
  });
}

const MEMORY_PARTS = ["weights", "experts", "drafter", "kv", "work"];
const partName = (part) => ({ weights: t("weights"), experts: t("experts"), drafter: t("drafterPart"), kv: t("kvPart"), work: t("workPart") })[part];
const partColor = (part) => `part-${part}`;

function renderMemory(engine, host) {
  const devices = engine.memory?.devices || [];
  const names = engine.ready?.gpu?.devices || [];
  const beside = engine.memory?.host || {};
  redraw("memory", [engine.memory, names.map((device) => device.name), host?.memory_total], () => {
    const row = (label, used, of, held, room) => {
      const items = MEMORY_PARTS.filter((part) => held[part] > 0);
      return element("div", "memory-row",
        element("div", "", element("span", "", label), element("span", "", element("b", "", gib(used, 2)), ` / ${of}`)),
        stack(items.map((part) => [held[part], partColor(part), `${partName(part)} ${gib(held[part], 2)} GiB`]), room),
        legend(items.map((part) => [partColor(part), partName(part), gib(held[part], 2)])));
    };
    const rows = devices.map((device, index) => row(`${t("vram")}${devices.length > 1 ? ` · ${t("gpu")} ${names[index]?.device ?? index}` : ""}`,
      device.used, `${gib(device.budget, 2)} GiB`, device.parts, Math.max(device.budget, device.used)));
    const held = sum(Object.values(beside));
    if (held) rows.push(row(t("hostMemory"), held, `${gib(host?.memory_total)} GiB`, beside, Math.max(host?.memory_total || 0, held)));
    return [head(t("memoryPlacement")), ...(rows.length ? rows : [element("p", "empty", "—")])];
  });
}

function sparkline(now, value, top, name) {
  const points = samples.map((sample) => [sample.time, value(sample)]).filter(([time]) => time > now - WINDOW);
  const peak = top ?? Math.max(1, ...points.map(([, item]) => item || 0)) * 1.1;
  let line = "";
  let open = false;
  for (const [time, item] of points) {
    if (!Number.isFinite(item)) { open = false; continue; }
    line += `${open ? "L" : "M"}${(((time - now + WINDOW) / WINDOW) * 200).toFixed(1)} ${(27 - (Math.min(item, peak) / peak) * 25).toFixed(1)}`;
    open = true;
  }
  const path = svg("path", { d: line || "M0 27" });
  styled(path, { stroke: color(name) });
  return svg("svg", { viewBox: "0 0 200 28", preserveAspectRatio: "none", "aria-hidden": "true" }, path);
}

function renderSensors(now, engine, host) {
  if (!host?.server) return;
  const gpus = gpuList(engine, host);
  const sampleTime = samples.at(-1)?.time ?? null;
  redraw("sensors", [sampleTime, host.cpu_usage, host.memory_available, host.disk_read_bytes_per_second, gpus.map((g) => g.sensor?.pci)], () => {
    const rows = gpus.flatMap(({ device, sensor }, index) => {
      const label = (text) => (gpus.length > 1 ? `${text} ${device?.device ?? index}` : text);
      const targetPci = sensor?.pci || device?.pci;
      const of = (key) => (sample) => (targetPci ? sample.gpus.find((item) => item.pci === targetPci) : sample.gpus[index])?.[key];
      const temps = (sensor?.temperatures || []).map((item) => item.celsius).filter(Number.isFinite);
      const hottest = temps.length ? Math.max(...temps) : null;
      return [
        [label(t("gpuBusy")), number(sensor?.busy_percent), "%", sparkline(now, of("busy"), 100, "decode")],
        [label(t("gpuTemperature")), number(hottest), "°C", sparkline(now, of("temperature"), 100, "text")],
        [label(t("gpuPower")), number(sensor?.power_watts), sensor?.power_cap_watts ? `/ ${number(sensor.power_cap_watts)} W` : "W", sparkline(now, of("power"), 100, "text")],
      ];
    });
    rows.push(
      [t("cpu"), number(host.cpu_usage), "%", sparkline(now, (sample) => sample.cpu, 100, "muted")],
      [t("memory"), gib(host.memory_total - host.memory_available), `/ ${gib(host.memory_total)} GiB`, sparkline(now, (sample) => sample.memory, 100, "muted")],
      [t("disk"), number(mibRate(host.disk_read_bytes_per_second), 1), "MiB/s", sparkline(now, (sample) => sample.disk_read, null, "muted")],
    );
    return rows.map(([label, value, after, line]) =>
      element("div", "", element("span", "", label), line, element("p", "", element("b", "", value), element("small", "", ` ${after}`))));
  });
}

// ---- the model ----

// How the model is built and where its experts are (/dashboard/model), of the version the status gave.
let model = null;
let asking = false;
let selectedLayer = null;

async function askModel(version) {
  if (asking || !version || model?.version === version) return;
  asking = true;
  const startedAt = serverStarted;
  try {
    const response = await fetchJsonWithTimeout("/dashboard/model", { headers: authorized(), cache: "no-store" });
    if (response.ok && startedAt === serverStarted) {
      model = response.data;
    }
  } catch { /* the status poll reports an unreachable server */ }
  asking = false;
  if (model && latest && !$("tab-model").hidden) renderModel(latest);
}

const PLACES = { v: "vram", l: "vram", h: "host", d: "drive" };
const placeName = (place) => ({ vram: t("vram"), host: t("hostMemory"), drive: t("drive") })[place];
const placeColor = (place) => `place-${place}`;

/// Each layer's experts: how many are at each place, and how its uses fall on them. A partially resident model counts the uses its VRAM
/// served; a store's are those of the experts there now.
function expertLayers(experts) {
  return (experts?.layer || []).map((layer, index) => {
    const places = [...experts.places[index]];
    const uses = experts.uses[index];
    const count = { vram: 0, host: 0, drive: 0 };
    const used = { vram: 0, host: 0, drive: 0 };
    places.forEach((letter, expert) => { count[PLACES[letter]] += 1; used[PLACES[letter]] += uses[expert] || 0; });
    const total = sum(uses);
    const served = experts.served[index];
    if (Number.isFinite(served)) { used.vram = served; used.host = total - served; used.drive = 0; }
    return { layer, places, uses, count, used, total };
  });
}

function renderModel({ server, engine }) {
  const ready = engine.ready || {};
  const recent = engine.activity.recent.slice(-40);
  const layers = expertLayers(model?.experts);
  const structure = model?.structure || {};
  const memory = engine.memory;
  const base = [model?.version, engine.state, requestsKey(engine.activity)];
  redraw("model-facts", base, () => modelFacts(server, ready, structure));
  redraw("model-tiles", base, () => modelTiles(ready, structure, layers, memory, recent));
  redraw("layers", [...base, selectedLayer], () => (layers.length ? expertChart(layers) : layerChart(structure, model?.layers)));
  redraw("model-columns", base, () => modelColumns(structure, layers, memory, recent));
  redraw("performance", base, () => performanceStrips(recent, layers));
}

function modelFacts(server, ready, structure) {
  const placement = ready.placement || {};
  const slots = Array.isArray(placement.expert_slots) ? placement.expert_slots : null;
  const group = (title, rows) => [element("h2", "", title), facts(element("dl", "facts"), rows)];
  const has = (value) => value !== null && value !== undefined;
  return [
    element("h1", "", server.model_name || server.alias), element("p", "quant", server.quantization || ""),
    ...group(t("model"), [
      [t("provider"), server.provider],
      has(structure.bytes) && [t("files"), `${number(structure.bytes / 1e9, 1)} GB`],
      has(structure.tensors) && [t("tensors"), number(structure.tensors)],
      has(ready.vision) && [t("imageInput"), ready.vision ? t("yes") : t("no")],
      Array.isArray(placement.lora) && placement.lora.length > 0 && ["LoRA", number(placement.lora.length)],
    ]),
    ...group(t("structure"), [
      [t("architecture"), structure.architecture || ready.architecture],
      [t("layers"), number(structure.layers)],
      has(structure.width) && [t("width"), number(structure.width)],
      has(structure.ffn) && [t("ffn"), number(structure.ffn)],
      has(structure.heads) && [t("heads"), has(structure.kv_heads) ? `${number(structure.heads)} Q · ${number(structure.kv_heads)} K/V` : number(structure.heads)],
      has(structure.window) && [t("window"), t("tokens", number(structure.window))],
      has(structure.experts) && [t("expertsPerLayer"), number(structure.experts)],
      has(structure.experts_used) && [t("expertsUsed"), number(structure.experts_used)],
      has(structure.vocabulary) && [t("vocabulary"), number(structure.vocabulary)],
      has(structure.context) && [t("contextLimit"), number(structure.context)],
    ]),
    ...group(t("runtime"), [
      [t("devices"), (ready.gpu?.devices || []).map((device) => device.name).join(" + ") || server.devices.join(", ")],
      (ready.gpu?.devices || []).length > 1 && [t("splitMode"), server.split_mode],
      [t("context"), number(ready.context ?? server.context)],
      has(ready.slot_context) && ready.slot_context !== (ready.context ?? server.context) && [t("slotContext"), number(ready.slot_context)],
      has(ready.parallel) && [t("parallelSlots"), parallelLabel(ready)],
      has(ready.slot_layout) && [t("concurrencyMode"), ready.slot_layout],
      ready.pressure && ready.pressure !== "none" && [t("pressure"), ready.pressure, "warn"],
      placement.expert_keep?.keep && [t("expertKeep"), `${number(placement.expert_keep.keep)} / 384`],
      has(structure.experts) && !slots && has(placement.resident) && [t("residency"), placement.resident ? t("fullyResident") : t("partiallyResident")],
      slots && [t("expertSlots"), slots.map((count) => number(count)).join(" + ")],
      has(placement.host_expert_bytes) && [t("hostBudget"), sizeGiB(placement.host_expert_bytes)],
      ready.placement && [t("kv"), kvLabel(placement)],
      [t("prefillBatch"), number(placement.prefill_batch_size ?? server.batch_size)],
      [t("gemm"), server.gemm.toUpperCase()],
      [t("speculation"), speculationLabel(ready) || null],
      has(ready.state_bytes) && [t("sequenceState"), sizeGiB(ready.state_bytes)],
      has(ready.loaded_seconds) && [t("loadedIn"), seconds(ready.loaded_seconds)],
    ]),
  ];
}

// Of a generated token's experts, those the GPU computed: held in VRAM, or read from host memory.
const gpuComputed = (entry) => percent((entry.experts?.vram || 0) + (entry.experts?.assist || 0),
  (entry.experts?.vram || 0) + (entry.experts?.assist || 0) + (entry.experts?.cpu || 0));
const vramFound = (entry) => percent(entry.experts?.vram, sum(["vram", "host", "drive", "cpu"].map((place) => entry.experts?.[place])));
/// Whether requests ran on a partially resident model, whose CPU computes what VRAM does not hold.
const isShared = (recent) => recent.some((entry) => entry.experts && "assist" in entry.experts);

function modelTiles(ready, structure, layers, memory, recent) {
  const devices = memory?.devices || [];
  const vram = devices.length === 0 ? tile(t("vram"), "—", "GiB")
    : tile(t("vram"), gib(sum(devices.map((device) => device.used)), 2), `/ ${gib(sum(devices.map((device) => device.budget)), 2)} GiB`);
  const withExperts = recent.filter((entry) => entry.experts);
  const last = (read, digits) => number(median(withExperts.map(read)), digits);
  if (layers.length) {
    const held = sum(layers.map((layer) => layer.count.vram));
    const all = sum(layers.map((layer) => layer.places.length));
    const placed = tile(t("expertsInVram"), number(percent(held, all)), `%  ${number(held)} / ${number(all)}`);
    if (isShared(recent)) {
      return [placed, tile(t("gpuCompute"), last(gpuComputed), "%"), tile(t("cpuCompute"), last((entry) => entry.experts.cpu_ms, 1), t("msPerToken")), vram];
    }
    if (withExperts.length) {
      return [placed, tile(t("vramHits"), last(vramFound), "%"), tile(t("driveReads"), last((entry) => entry.experts.drive, 1), t("perToken")), vram];
    }
    return [placed, tile(t("layers"), number(structure.layers)), tile(t("experts"), sizeOf(memory, "experts"), "GiB"), vram];
  }
  const placement = model?.layers;
  if (placement) {
    const host = placement.ffn_host.filter(Boolean).length;
    const moved = sum(placement.ffn_host.map((there, layer) => (there ? structure.ffn_bytes[layer] : 0)));
    return [tile(t("ffnInVram"), number(placement.ffn_host.length - host), t("layersUnit", number(placement.ffn_host.length))),
      tile(t("transfer"), gib(moved, 2), t("perPass")), tile(t("kvPart"), gib(sum(placement.kv_bytes), 2), "GiB"), vram];
  }
  return [tile(t("layers"), number(structure.layers)), tile(t("weights"), sizeOf(memory, "weights"), "GiB"), tile(t("kvPart"), sizeOf(memory, "kv"), "GiB"), vram];
}

/// A part's GiB over every device and the host.
const sizeOf = (memory, part) => (memory ? gib(sum(memory.devices.map((device) => device.parts[part])) + (memory.host[part] || 0), 2) : "—");

/// A row of columns, one a layer, to choose one from. `columns` give each its title and its segments, bottom first: [share of the
/// height, colour]; several strips stand one under the other.
function layerColumns(columns, strips) {
  const chosen = columns.findIndex(({ layer }) => layer === selectedLayer);
  const at = chosen < 0 ? 0 : chosen;
  const buttons = columns.map(({ layer, title, segments }, index) => {
    const button = element("button", "", segments.map((segment) => element("span", "", segment.map(([part, name]) =>
      styled(element("i"), { height: `${part * 100}%`, background: color(name) })))));
    button.type = "button";
    button.title = title;
    button.setAttribute("aria-label", title);
    button.setAttribute("aria-pressed", String(index === at));
    button.tabIndex = index === at ? 0 : -1;
    button.addEventListener("click", () => chooseLayer(layer));
    return button;
  });
  const row = element("div", `layer-columns strips-${strips.length}`, buttons);
  // (one stop for the keyboard, whose arrows go from layer to layer)
  row.addEventListener("keydown", (event) => {
    const next = at + ({ ArrowRight: 1, ArrowLeft: -1 }[event.key] || 0);
    if (next === at || !columns[next]) return;
    event.preventDefault();
    chooseLayer(columns[next].layer);
  });
  const names = strips.length > 1 && element("div", `strip-names strips-${strips.length}`, strips.map((name) => element("span", "", name)));
  return [at, element("div", "scroll", element("div", "layer-chart", names, element("div", "", row,
    element("div", "time-axis", element("span", "", t("layer", columns[0].layer)), element("span", "", t("layer", columns.at(-1).layer))))))];
}

function chooseLayer(layer) {
  selectedLayer = layer;
  renderTab();
  document.querySelector(".layer-columns [aria-pressed=true]")?.focus();
}

const mib = (bytes) => number(bytes / 2 ** 20, 1);

/// A model without routed experts: each layer's bytes, and which lie in host memory where the engine tells.
function layerChart(structure, placement) {
  if (!structure.layer?.length) return [];
  const rows = structure.layer.map((layer, index) => ({
    layer, ffn: structure.ffn_bytes[index], attention: structure.attention_bytes[index], kv: placement?.kv_bytes?.[layer] || 0,
    ffnHost: Boolean(placement?.ffn_host?.[layer]), kvHost: Boolean(placement?.kv_host?.[layer]),
  }));
  const peak = Math.max(1, ...rows.map((row) => row.ffn + row.attention + row.kv));
  const [at, chart] = layerColumns(rows.map((row) => ({
    layer: row.layer, title: t("layer", row.layer),
    segments: [[[row.ffn / peak, row.ffnHost ? "place-host" : "place-vram"], [row.attention / peak, "layer-attention"], [row.kv / peak, row.kvHost ? "layer-kv-host" : "layer-kv"]]],
  })), [""]);
  const row = rows[at];
  const where = (host) => (host ? t("host") : t("vram"));
  const items = [["place-vram", t("ffn")], ["layer-attention", t("attention")], placement && ["layer-kv", t("kvPart")],
    rows.some((item) => item.ffnHost) && ["place-host", t("ffnHost")], rows.some((item) => item.kvHost) && ["layer-kv-host", t("kvHost")]].filter(Boolean);
  const value = (label, bytes, host) => element("span", "", element("small", "", label), element("b", "", mib(bytes)), element("small", "", `MiB${placement ? ` · ${where(host)}` : ""}`));
  return [element("div", "section-head", element("h2", "", t("layerPlacement")), legend(items)), chart,
    element("div", "chosen", element("div", "chosen-line", element("strong", "", t("layer", row.layer)), value(t("attention"), row.attention, false),
      placement && value(t("kvPart"), row.kv, row.kvHost), value(t("ffn"), row.ffn, row.ffnHost)))];
}

/// A mixture of experts: where each layer's experts are and how its uses fall on them; the chosen layer's, expert by expert.
function expertChart(layers) {
  const places = ["vram", "host", "drive"].filter((place) => layers.some((layer) => layer.count[place]));
  const used = layers.some((layer) => layer.total > 0);
  const [at, chart] = layerColumns(layers.map((layer) => ({
    layer: layer.layer, title: `${t("layer", layer.layer)} · ${places.map((place) => `${placeName(place)} ${number(layer.count[place])}`).join(" · ")}`,
    segments: [places.map((place) => [layer.count[place] / layer.places.length, placeColor(place)]),
      ...(used ? [places.map((place) => [layer.total ? layer.used[place] / layer.total : 0, placeColor(place)])] : [])],
  })), used ? [t("placement"), t("uses")] : [t("placement")]);
  const layer = layers[at];
  const value = (label, text) => element("span", "", element("small", "", label), element("b", "", text));
  const order = layer.places.map((letter, expert) => [layer.uses[expert] || 0, PLACES[letter]]).sort((a, b) => b[0] - a[0]);
  const width = Math.max(1, order.length * 3);
  const top = Math.max(1, order[0]?.[0] ?? 0);
  const paths = places.map((place) => svg("path", { d: order.map(([, there], index) => (there === place ? `M${index * 3} 88h3v24h-3z` : "")).join("") || "M0 0", class: placeColor(place) }));
  const bars = svg("path", { d: order.map(([uses], index) => (uses ? `M${index * 3} 82V${(82 - Math.max(1, (uses / top) * 80)).toFixed(1)}h2.4V82z` : "")).join("") || "M0 0", class: "uses" });
  const detail = layer.total > 0 && element("div", "expert-order",
    element("div", "strip-names", element("span", "", t("uses")), element("span", "", t("placement"))),
    element("div", "", svg("svg", { viewBox: `0 0 ${width} 112`, preserveAspectRatio: "none", role: "img", "aria-label": t("byUse") }, bars, ...paths),
      element("div", "time-axis", element("span", "", t("rank", 1)), element("span", "", t("byUse")), element("span", "", t("rank", number(order.length))))));
  return [element("div", "section-head", element("h2", "", t("layerExperts")), legend(places.map((place) => [placeColor(place), placeName(place)]))), chart,
    element("div", "chosen", element("div", "chosen-line", element("strong", "", t("layer", layer.layer)), ...places.map((place) => value(placeName(place), number(layer.count[place]))),
      layer.total > 0 && value(t("vramHits"), share(percent(layer.used.vram, layer.total)))), detail)];
}

/// Rows of [label, value, share, colour] as a table with their share.
const shareTable = (title, valueTitle, rows) => table(element("table"), [[title], [valueTitle, "n"], [t("share"), "n"]],
  rows.map(([label, value, part, name]) => [name ? [swatch(name), label] : label, value, part === null ? "" : share(part)]));

function modelColumns(structure, layers, memory, recent) {
  const columns = [];
  if (memory) {
    const bytes = { vram: {}, host: { ...memory.host }, drive: {} };
    for (const device of memory.devices) for (const [part, held] of Object.entries(device.parts)) bytes.vram[part] = (bytes.vram[part] || 0) + held;
    // (what only the drive holds: those layers' experts at their size)
    const drive = sum(layers.map((layer) => {
      const index = structure.layer?.indexOf(layer.layer) ?? -1;
      return index < 0 ? 0 : (structure.expert_bytes[index] / layer.places.length) * layer.count.drive;
    }));
    if (drive) bytes.drive.experts = drive;
    const places = ["vram", "host", "drive"].filter((place) => place !== "drive" || drive);
    const peak = Math.max(1, ...places.flatMap((place) => Object.values(bytes[place])).filter(Number.isFinite));
    const cell = (held, place) => (held ? [styled(element("span", "bar"), { width: `${(held / peak) * 45}%`, background: color(placeColor(place)) }), gib(held, 2)] : null);
    columns.push(element("section", "", head(t("memory")), table(element("table", "bars"), [[t("itemGib")], ...places.map((place) => [placeName(place), "n"])],
      MEMORY_PARTS.filter((part) => places.some((place) => bytes[place][part])).map((part) => [partName(part), ...places.map((place) => cell(bytes[place][part], place))]),
      [t("total"), ...places.map((place) => gib(sum(Object.values(bytes[place])), 2))])));
  }
  const measured = recent.filter((entry) => entry.experts);
  const middle = (read) => median(measured.map(read)) || 0;
  const right = [];
  if (isShared(recent)) {
    const wait = middle((entry) => entry.experts.wait_ms);
    const cpu = middle((entry) => entry.experts.cpu_ms);
    const total = Math.max(middle((entry) => 1000 / decodeRate(entry)), wait + cpu);
    const time = [[t("gpuWait"), wait, "place-vram"], [t("cpuExperts"), cpu, "place-host"], [t("other"), total - wait - cpu, "part-work"]];
    right.push(head(t("tokenTime"), `${number(total, 1)} ms`), stack(time.map(([label, value, name]) => [value, name, label])),
      shareTable("", "ms", time.map(([label, value, name]) => [label, number(value, 1), percent(value, total), name])));
    const done = [[t("gpu"), "vram", "place-vram"], [t("gpuTransferred"), "assist", "place-assist"], [t("cpu"), "cpu", "place-host"]].map(([label, key, name]) => [label, middle((entry) => entry.experts[key]), name]);
    const all = sum(done.map(([, value]) => value));
    right.push(shareTable(t("computedOn"), t("perToken"), [...done.map(([label, value, name]) => [label, number(value), percent(value, all), name]),
      [t("swaps"), number(middle((entry) => entry.experts.swaps), 1), null]]));
  } else if (measured.length) {
    const places = ["vram", "host", "drive", "cpu"];
    const label = (place) => (place === "cpu" ? t("cpu") : placeName(place));
    const name = (place) => (place === "cpu" ? "place-assist" : placeColor(place));
    const found = places.map((place) => [place, middle((entry) => entry.experts[place])]).filter(([place, value]) => place !== "cpu" || value);
    const all = sum(found.map(([, value]) => value));
    right.push(head(t("foundInDecode")), stack(found.map(([place, value]) => [value, name(place), label(place)])),
      shareTable("", t("perToken"), found.map(([place, value]) => [label(place), number(value, value < 10 ? 1 : 0), percent(value, all), name(place)])));
    const read = places.slice(0, 3).map((place) => [place, sum(recent.map((entry) => entry.prefill_experts?.[place]))]);
    const count = sum(read.map(([, value]) => value));
    if (count) right.push(shareTable(t("foundInPrefill"), t("countUnit"), read.map(([place, value]) => [label(place), number(value), percent(value, count), name(place)])));
  }
  if (structure.types?.length && right.length < 5) {
    const all = structure.bytes;
    const types = structure.types.slice(0, 6);
    right.push(shareTable(t("weightFormats"), "GB", types.map(([kind, size]) => [kind, number(size / 1e9, 2), percent(size, all)])));
  }
  if (right.length) columns.push(element("section", "", right));
  return columns;
}

/// The latest requests as dots on a line, with their median.
function strip(label, values, after, digits, { log = false, note } = {}) {
  const found = values.filter(Number.isFinite).filter((value) => !log || value > 0);
  if (!found.length) return null;
  const scale = log ? Math.log : (value) => value;
  const [low, high] = [Math.min(...found.map(scale)), Math.max(...found.map(scale))];
  const pad = (high - low) * 0.06 || Math.abs(high) * 0.05 || 1;
  const at = (value) => ((scale(value) - low + pad) / (high - low + 2 * pad)) * 100;
  const back = log ? Math.exp : (value) => value;
  const middle = median(found);
  const dots = found.map((value) => {
    const dot = styled(element("i"), { left: `${at(value)}%` });
    dot.title = `${number(value, digits)} ${after}`;
    return dot;
  });
  return element("div", "strip", element("div", "", element("span", "", label), element("p", "", element("b", "", number(middle, digits)), element("small", "", ` ${after}`))),
    element("div", "dots", dots, styled(element("span", "middle"), { left: `${at(middle)}%` })),
    element("div", "time-axis", element("span", "", number(back(low), digits)), note && element("span", "", note), element("span", "", number(back(high), digits))));
}

function performanceStrips(recent, layers) {
  const strips = [
    strip(t("decode"), recent.map(decodeRate), "tok/s", 1),
    strip(t("prefill"), recent.map(prefillRate), "tok/s", 0, { note: t("freshFrom", PREFILL_RATE_TOKENS) }),
    strip(t("firstToken"), recent.map((entry) => entry.ttft_seconds), "s", 2, { log: true, note: t("logScale") }),
    strip(t("speculative"), recent.map(acceptance), "%", 0),
    layers.length > 0 && (isShared(recent) ? strip(t("gpuCompute"), recent.filter((entry) => entry.experts).map(gpuComputed), "%", 0)
      : strip(t("vramHits"), recent.filter((entry) => entry.experts).map(vramFound), "%", 0)),
  ].filter(Boolean);
  return strips.length ? [head(t("performance"), t("medianOf", number(recent.length))), element("div", "strips", strips)] : [];
}

// ---- requests ----

const FILTERS = {
  all: ["all", () => true],
  none: ["noReuse", (entry) => !entry.cached_tokens],
  slow: ["slowFirst", (entry) => entry.ttft_seconds >= 1],
};
let requestFilter = "all";
let selectedRequest = null;

const requestId = (entry) => entry?.id ?? entry?.time;
function chooseRequest(entry) {
  selectedRequest = requestId(entry);
  renderTab();
}

function renderRequests({ activity }) {
  const { recent } = activity;
  const key = requestsKey(activity);
  const chosen = recent.find((entry) => requestId(entry) === selectedRequest) || recent.at(-1);
  const chosenKey = requestId(chosen);
  const rates = recent.map(decodeRate);
  redraw("request-tiles", key, () => {
    const first = recent.map((entry) => entry.ttft_seconds);
    const [reused, read] = [sum(recent.map((entry) => entry.cached_tokens)), sum(recent.map((entry) => entry.prompt_tokens))];
    return [
      tile(t("decodeMedian"), number(median(rates), 1), "tok/s", `p5 ${number(quantile(rates, 0.05), 1)}`),
      tile(t("firstTokenMedian"), number(median(first), 2), "s", `p95 ${number(quantile(first, 0.95), 1)} s`),
      tile(t("prefillMedian"), number(median(recent.map(prefillRate))), "tok/s", t("freshFrom", PREFILL_RATE_TOKENS)),
      tile(t("cacheReuse"), number(percent(reused, read)), "%", `${number(reused)} / ${number(read)}`),
    ];
  });
  redraw("scatter", [key, chosenKey], () => scatter(recent, chosen));
  redraw("request-detail", [key, chosenKey], () => (chosen ? requestDetail(chosen, median(rates)) : [element("p", "empty", t("noRequests"))]));
  redraw("request-filters", [key, requestFilter], () => Object.entries(FILTERS).map(([name, [label, test]]) => {
    const button = element("button", "", t(label), element("small", "", ` ${number(recent.filter(test).length)}`));
    button.type = "button";
    button.setAttribute("aria-pressed", String(name === requestFilter));
    button.addEventListener("click", () => { requestFilter = name; renderTab(); });
    return button;
  }));
  redraw("request-table", [key, requestFilter, chosenKey], () => {
    const rows = recent.filter(FILTERS[requestFilter][1]).reverse();
    const longest = Math.max(...rows.map(totalSeconds), 0.001);
    return tableParts([[t("time")], [t("resumedFrom")], [t("prompt"), "n"], [t("fresh"), "n"], [t("duration"), "times"], [t("firstToken"), "n"],
      [t("decodeRate"), "n"], [t("acceptance"), "n"], [t("completion"), "n"], [t("result"), "n"]], rows.map((entry) => {
      const pick = element("button", "link", clock(entry.time));
      pick.type = "button";
      pick.addEventListener("click", () => chooseRequest(entry));
      const total = totalSeconds(entry);
      const bar = styled(element("div", "", timeBar(parts(entry), total)), { width: `${(total / longest) * 82}%` });
      return Object.assign([pick, resumeName(entry.resumed_from), number(entry.prompt_tokens), number(prefillFresh(entry)), element("div", "time-cell", bar, seconds(total)),
        seconds(entry.ttft_seconds), number(decodeRate(entry), 1), share(acceptance(entry)), number(entry.completion_tokens), finishName(entry.finish_reason)],
      { current: entry === chosen });
    }));
  });
}

/// Each request's decode speed by the context it ended with.
function scatter(recent, chosen) {
  const points = recent.filter((entry) => Number.isFinite(decodeRate(entry)));
  const title = head(t("contextAndSpeed"), "tok/s");
  if (!points.length) return [title, element("p", "empty", t("noRequests"))];
  const rates = points.map(decodeRate);
  const spread = Math.max(...rates) - Math.min(...rates) || Math.max(...rates) * 0.2 || 1;
  const step = niceStep(spread * 1.3, 4);
  const bottom = Math.max(0, Math.floor((Math.min(...rates) - spread * 0.1) / step) * step);
  const top = Math.ceil((Math.max(...rates) + spread * 0.1) / step) * step;
  const wide = niceStep(Math.max(...points.map(contextOf)) * 1.05, 4);
  const right = Math.ceil((Math.max(...points.map(contextOf)) * 1.02) / wide) * wide;
  const plot = element("div", "scatter-plot");
  const digits = step < 1 ? 1 : 0;
  for (let value = bottom; value <= top + step / 2; value += step) {
    plot.append(styled(element("span", "level", element("small", "", number(value, digits))), { bottom: `${((value - bottom) / (top - bottom)) * 100}%` }));
  }
  for (const entry of points) {
    const dot = styled(element("button", entry === chosen ? "current" : ""), {
      left: `${(contextOf(entry) / right) * 100}%`, bottom: `${((decodeRate(entry) - bottom) / (top - bottom)) * 100}%`,
    });
    dot.type = "button";
    dot.title = `${clock(entry.time)} · ${t("tokens", number(contextOf(entry)))} · ${number(decodeRate(entry), 1)} tok/s`;
    dot.setAttribute("aria-label", dot.title);
    dot.addEventListener("click", () => chooseRequest(entry));
    plot.append(dot);
  }
  return [title, plot, element("div", "time-axis scatter-axis", element("span", "", "0"), element("span", "", t("contextTokens")), element("span", "", number(right)))];
}

function requestDetail(entry, middle) {
  const times = parts(entry);
  const rate = decodeRate(entry);
  const read = prefillRate(entry);
  const of = rate && middle ? Math.round(100 * (rate / middle - 1)) : null;
  return [
    element("div", "section-head", element("h2", "", clock(entry.time)), element("p", "", element("b", "", seconds(totalSeconds(entry))))),
    timeBar(times), legend(["restore", "prefill", "decode"].map((part) => [part, t(part), seconds(times[part])])),
    facts(element("dl", "facts two"), [
      [t("prompt"), number(entry.prompt_tokens)], [t("completion"), number(entry.completion_tokens)],
      [t("reused"), number(entry.cached_tokens)], [t("fresh"), number(prefillFresh(entry))],
      [t("prefill"), read === null ? "—" : `${number(read)} tok/s`], [t("firstToken"), seconds(entry.ttft_seconds)],
      [t("decode"), rate === null ? "—" : `${number(rate, 1)} tok/s`], [t("ofMedian"), of === null ? "—" : `${of < 0 ? "−" : "+"}${number(Math.abs(of))}%`],
      [t("speculative"), drafterShares(entry) || "—"], [t("tokensPerPass"), entry.decode_passes ? number(entry.completion_tokens / entry.decode_passes, 1) : "—"],
      [t("resumedFrom"), resumeName(entry.resumed_from)], [t("result"), finishName(entry.finish_reason)],
      entry.experts && ("assist" in entry.experts ? [t("gpuCompute"), share(gpuComputed(entry))] : [t("vramHits"), share(vramFound(entry))]),
      entry.experts && (entry.experts.drive !== undefined ? [t("driveReads"), `${number(entry.experts.drive, 1)} ${t("perToken")}`] : [t("cpuCompute"), `${number(entry.experts.cpu_ms, 1)} ${t("msPerToken")}`]),
    ]),
  ];
}

// ---- environment ----

function renderEnvironment({ now, engine, host, server }) {
  if (host?.server) {
    $("host-chip").textContent = host.host_name || "";
    facts($("host-facts"), [
      [t("os"), host.os],
      [t("kernel"), host.kernel],
      [t("architecture"), host.architecture],
      [t("cpu"), host.cpu],
      [t("cores"), t("coresValue", host.physical_cores ?? "—", host.logical_cores)],
      [t("cpuTemperature"), celsius(host.cpu_temperature) || "—"],
      host.load_average && [t("loadAverage"), host.load_average.map((value) => number(value, 2)).join(" / ")],
      [t("memory"), `${gib(host.memory_total - host.memory_available)} / ${gib(host.memory_total)} GiB`],
      [t("swap"), `${gib(host.swap_used)} / ${gib(host.swap_total)} GiB`],
      [t("hostUptime"), duration(host.uptime_seconds)],
      [t("uptime"), duration(now - server.started)],
      [t("serverProcesses"), `${number(host.server.processes)} (PID ${host.server.pid})`],
      [t("serverMemory"), sizeGiB(host.server.memory)],
      [t("serverCpu"), `${number(host.server.cpu_usage)}%`],
      [t("diskRead"), `${number(mibRate(host.disk_read_bytes_per_second), 1)} MiB/s`],
      [t("serverReadIo"), `${number(mibRate(host.server_read_io_bytes_per_second), 1)} MiB/s`],
    ]);
    const gpus = gpuList(engine, host);
    const names = gpus.map((item) => item.device?.name).filter(Boolean);
    $("gpu-summary").textContent = names.length > 1 && names.every((name) => name === names[0]) ? `${names.length}× ${names[0]}` : "";
    $("gpu-facts").replaceChildren(...gpus.map(({ device, sensor }) => element("div", "", element("h3", "", device ? `${t("gpu")} ${device.device} · ${device.name}` : sensor?.pci || t("gpu")),
      facts(element("dl", "facts"), [
        [t("pci"), device?.pci || sensor?.pci],
        ...(sensor?.temperatures || []).map((item) => [item.label, `${number(item.celsius)}°C${item.critical ? ` / ${number(item.critical)}°C` : ""}`]),
        sensor && [t("busy"), `${number(sensor.busy_percent)}%`],
        sensor && [t("power"), `${number(sensor.power_watts, 1)} W`],
        sensor?.power_cap_watts != null && [t("powerCap"), `${number(sensor.power_cap_watts)} W`],
        sensor?.fan_rpm != null && [t("fan"), `${number(sensor.fan_rpm)} rpm`],
        sensor?.fan_percent != null && [t("fan"), `${number(sensor.fan_percent)}%`],
        sensor?.clock_mhz != null && [t("clock"), `${number(sensor.clock_mhz)} MHz`],
        sensor?.vram_total != null && [t("deviceMemory"), `${gib(sensor.vram_used)} / ${gib(sensor.vram_total)} GiB`],
        device && [t("allocated"), `${gib(device.allocated_bytes)} / ${gib(device.budget_bytes)} GiB`],
        !sensor && [t("sensors"), t("none")],
      ]))));
  }
  const speculation = speculationLabel(engine.ready);
  $("version-chip").textContent = `v${server.version}${server.commit ? ` (${server.commit})` : ""} · ${server.backend}`;
  redraw("settings-facts", [server, speculation], () => [...facts(element("dl"), [
    [t("startedModel"), server.model, "path"],
    [t("quantization"), server.quantization],
    // (the MTP drafter is the Qwen3.8 bundles'; DeepSeek-V4.1's DSpark is a file beside its model)
    server.mtp && [t("drafter"), server.model_draft || t("none"), server.model_draft ? "path" : ""],
    server.mtp && [t("draftMax"), server.model_draft ? number(server.draft_max) : t("off")],
    [t("speculation"), speculation || "—"],
    [t("parallelSlots"), server.parallel ?? t("auto")],
    server.model_vision && [t("visionModel"), server.model_vision, "path"],
    server.engram && [t("engram"), server.engram],
    server.expert_keep != null && [t("expertKeep"), `${number(server.expert_keep)} / 384`],
    server.prefix_cache !== undefined && [t("prefixCache"), server.prefix_cache ? t("on") : t("off")],
    server.keep_conversation !== undefined && [t("keepConversation"), server.keep_conversation ? t("on") : t("off")],
    [t("context"), t("tokens", number(server.context))],
    [t("prefillBatch"), server.batch_size ? number(server.batch_size) : t("auto")],
    [t("devices"), server.devices.join(", ")],
    [t("vramBudget"), server.vram_gib ? `${server.vram_gib.map((value) => number(value, 1)).join(" + ")} GiB` : t("auto")],
    [t("splitMode"), server.split_mode],
    [t("stateRam"), server.state_ram_gib > 0 ? `${number(server.state_ram_gib, 1)} GiB` : t("auto")],
    [t("gemm"), server.gemm],
    [t("gemmMin"), number(server.gemm_min_batch)],
    [t("address"), server.address],
    [t("apiKey"), server.api_key ? t("required") : t("notRequired")],
    [t("defaultTemp"), server.temperature == null ? t("modelCard") : number(server.temperature, 2)],
    [t("topK"), server.top_k == null ? t("modelCard") : number(server.top_k)],
    [t("topP"), server.top_p == null ? t("modelCard") : number(server.top_p, 2)],
    [t("minP"), server.min_p == null ? t("modelCard") : number(server.min_p, 2)],
    [t("presencePenalty"), server.presence_penalty == null ? t("modelCard") : number(server.presence_penalty, 2)],
    [t("defaultSeed"), server.seed == null ? t("freshSeed") : String(server.seed)],
    [t("defaultEffort"), server.reasoning_effort],
    [t("startupTimeout"), `${number(server.startup_timeout)} s`],
  ]).childNodes]);
}

// ---- the service log ----

let logNext = 0;
let logTimer = 0;
let logInFlight = false;
let logPending = false;
let logEpoch = 0;
const LOG_DOM_LINES = 2000;
const LOG_LINE = /^(\S+)\s+(TRACE|DEBUG|INFO|WARN|ERROR)\s+(.*)$/s;

function logVisible(item) {
  const filter = $("log-filter").value.trim().toLowerCase();
  const warnings = $("log-warnings").checked;
  return (!warnings || item.dataset.level === "WARN" || item.dataset.level === "ERROR")
    && (!filter || item.dataset.text.includes(filter));
}

function logItem(line) {
  const match = LOG_LINE.exec(line);
  const [stamp, level, text] = match ? [match[1], match[2], match[3]] : ["", "", line];
  const date = stamp ? new Date(stamp) : null;
  const item = element("li", level);
  const time = element("time", "", date && !Number.isNaN(date.getTime()) ? date.toLocaleTimeString(LANG, { hour12: false }) : "");
  if (stamp) time.dateTime = stamp;
  item.dataset.level = level;
  item.dataset.text = line.toLowerCase();
  item.append(time, element("span", "level", level), element("span", "text", text));
  item.hidden = !logVisible(item);
  return item;
}

async function pollLogs() {
  clearTimeout(logTimer);
  logTimer = 0;
  if (logInFlight) {
    logPending = true;
    return;
  }
  logInFlight = true;
  const epoch = logEpoch;
  let delay = $("tab-logs").hidden ? 4000 : 1500;
  try {
    const response = await fetchJsonWithTimeout(`/dashboard/logs?after=${logNext}`, { headers: authorized(), cache: "no-store" });
    if (response.ok) {
      const { next, lines } = response.data;
      if (epoch !== logEpoch) return;
      if (next < logNext) {
        // Server restarted before status poll noticed: clear and re-fetch from line 0 so startup logs are not lost.
        $("log").replaceChildren();
        logNext = 0;
        logPending = true;
        return;
      }
      logNext = next;
      if (lines.length) {
        const log = $("log");
        log.append(...lines.map(logItem));
        while (log.childElementCount > LOG_DOM_LINES) log.firstElementChild.remove();
        if ($("log-follow").checked) log.scrollTop = log.scrollHeight;
        if (lines.length >= 500) delay = 50;
      }
    }
  } catch { /* the status poll reports an unreachable server */ } finally {
    logInFlight = false;
    if (logPending) {
      logPending = false;
      logTimer = setTimeout(pollLogs, 0);
    } else {
      logTimer = setTimeout(pollLogs, document.hidden ? 5000 : delay);
    }
  }
}

function refilterLog() {
  for (const item of $("log").children) item.hidden = !logVisible(item);
  if ($("log-follow").checked) $("log").scrollTop = $("log").scrollHeight;
}

$("log-filter").addEventListener("input", refilterLog);
$("log-warnings").addEventListener("change", refilterLog);
$("log-follow").addEventListener("change", refilterLog);
$("log").addEventListener("scroll", () => {
  const log = $("log");
  $("log-follow").checked = log.scrollHeight - log.scrollTop - log.clientHeight < 24;
});

// ---- chat ----

const conversation = [];
let controller = null;
let chatEpoch = 0;
let effortChosen = false;

$("effort").addEventListener("change", () => { effortChosen = true; });

function setChatOpen(open) {
  document.body.classList.toggle("chat-open", open);
  $("chat").setAttribute("aria-hidden", String(!open));
  $("chat").inert = !open;
  if (open) $("prompt").focus();
}
$("chat-open").addEventListener("click", () => setChatOpen(true));
$("chat-close").addEventListener("click", () => setChatOpen(false));
$("chat-expand").addEventListener("click", () => $("chat").classList.toggle("wide"));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && document.body.classList.contains("chat-open") && !$("key-dialog").open) setChatOpen(false);
});

function renderText(node, text) {
  // Fenced code becomes a block; everything else stays text.
  node.replaceChildren(...text.split("```").map((part, index) => {
    if (index % 2 === 0) return document.createTextNode(part);
    const block = element("pre");
    block.append(element("code", "", part.replace(/^[\w+-]*\n/, "")));
    return block;
  }));
}

function messageElement(role) {
  const node = element("div", `message ${role}`);
  $("messages").append(node);
  return node;
}

function nearBottom(node) {
  return node.scrollHeight - node.scrollTop - node.clientHeight < 80;
}

function setBusy(busy) {
  const button = $("send");
  button.textContent = busy ? t("stop") : t("send");
  button.classList.toggle("stop", busy);
  button.type = busy ? "button" : "submit";
  $("chat-open").classList.toggle("busy", busy);
}

async function send() {
  const text = $("prompt").value.trim();
  if (!text || controller) return;
  const epoch = chatEpoch;
  $("prompt").value = "";
  resizePrompt();
  conversation.push({ role: "user", content: text });
  messageElement("user").textContent = text;

  const view = messageElement("assistant");
  const reasoningBox = element("details");
  const summary = element("summary", "", t("reasoning"));
  const reasoningText = element("div");
  reasoningBox.append(summary, reasoningText);
  reasoningBox.hidden = true;
  const content = element("div", "typing", t("thinking"));
  const meta = element("small", "meta");
  view.append(reasoningBox, content, meta);
  const messages = $("messages");
  messages.scrollTop = messages.scrollHeight;

  const answer = { role: "assistant", content: "", reasoning: "" };
  let timings = null;
  let usage = null;
  let finish = null;
  let failure = null;
  let sawDone = false;
  let frame = 0;
  const draw = () => {
    frame = 0;
    if (epoch !== chatEpoch) return;
    const follow = nearBottom(messages);
    if (answer.reasoning) {
      reasoningBox.hidden = false;
      reasoningText.textContent = answer.reasoning;
      if (!answer.content && !reasoningBox.dataset.touched) reasoningBox.open = true;
      if (!answer.content) content.textContent = "";
    }
    if (answer.content) {
      if (!reasoningBox.dataset.touched) reasoningBox.open = false;
      renderText(content, answer.content);
    }
    if (follow) messages.scrollTop = messages.scrollHeight;
  };
  const schedule = () => { if (!frame && epoch === chatEpoch) frame = requestAnimationFrame(draw); };
  summary.addEventListener("click", () => { reasoningBox.dataset.touched = "1"; });

  const body = {
    ...(latest?.server?.alias ? { model: latest.server.alias } : {}),
    messages: conversation.map((message) => (message.role === "assistant"
      ? { role: "assistant", content: message.content, ...(message.reasoning ? { reasoning_content: message.reasoning } : {}) }
      : message)),
    stream: true,
    stream_options: { include_usage: true },
    reasoning_effort: $("effort").value || "high",
  };
  const temperature = $("temperature").value.trim();
  if (temperature) body.temperature = Number(temperature);
  const limit = $("max-tokens").value.trim();
  if (limit) body.max_tokens = Number(limit);

  const myController = new AbortController();
  controller = myController;
  setBusy(true);
  let errorEvent = false;
  const handleLine = (rawLine, atEof = false) => {
    const line = rawLine.replace(/\r$/, "");
    if (line === "") {
      errorEvent = false;
      return;
    }
    if (line.startsWith(":")) {
      const progress = /prefill (\d+)\/(\d+)/.exec(line);
      if (progress && !answer.content && !answer.reasoning && epoch === chatEpoch) {
        content.textContent = `${t("prefilling")} ${number(percent(Number(progress[1]), Number(progress[2])))}%`;
      }
    } else if (line.startsWith("event:")) {
      errorEvent = line.slice(6).trim() === "error";
    } else if (line.startsWith("data:")) {
      const data = line.startsWith("data: ") ? line.slice(6) : line.slice(5);
      if (data === "[DONE]") {
        sawDone = true;
        return;
      }
      let chunk;
      try {
        chunk = JSON.parse(data);
      } catch {
        myController.abort();
        throw new Error(atEof ? t("streamInterrupted") : t("error"));
      }
      if (errorEvent) {
        myController.abort();
        throw new Error(chunk.error?.message || t("error"));
      }
      const choice = chunk.choices?.[0];
      if (choice?.delta?.reasoning_content) answer.reasoning += choice.delta.reasoning_content;
      if (choice?.delta?.content) answer.content += choice.delta.content;
      if (choice?.finish_reason) finish = choice.finish_reason;
      if (chunk.timings) timings = chunk.timings;
      if (chunk.usage) usage = chunk.usage;
      schedule();
    }
  };
  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: authorized({ "Content-Type": "application/json" }),
      body: JSON.stringify(body),
      signal: myController.signal,
    });
    if (!response.ok) {
      if (response.status === 401) openKeyDialog(true);
      const error = await response.json().catch(() => null);
      throw new Error(error?.error?.message || `HTTP ${response.status}`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline;
      while ((newline = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, newline);
        buffer = buffer.slice(newline + 1);
        handleLine(line, false);
      }
    }
    buffer += decoder.decode();
    if (buffer) {
      for (const line of buffer.split("\n")) handleLine(line, true);
    }
    if (!sawDone && !finish) {
      failure = t("streamInterrupted");
    }
  } catch (error) {
    failure = error.name === "AbortError" ? t("stopped") : error.message;
  } finally {
    if (controller === myController) {
      controller = null;
      setBusy(false);
    }
  }
  if (frame) cancelAnimationFrame(frame);
  if (epoch !== chatEpoch) return;
  draw();
  content.classList.remove("typing");
  if (!answer.content && !answer.reasoning) content.textContent = "";
  const notes = [];
  if (usage) {
    notes.push(t("tokens", number(usage.completion_tokens)));
    const cached = usage.prompt_tokens_details?.cached_tokens;
    if (cached) notes.push(`${t("reused")} ${number(cached)} / ${number(usage.prompt_tokens)}`);
  }
  if (timings?.decode_tokens_per_second && usage?.completion_tokens > 1) notes.push(`${number(timings.decode_tokens_per_second, 1)} tok/s`);
  if (timings?.ttft_seconds) notes.push(`${t("firstToken")} ${number(timings.ttft_seconds, 2)} s`);
  if (finish === "length") notes.push(t("length"));
  if (failure) {
    notes.push(failure);
    view.classList.toggle("error", !answer.content && !answer.reasoning);
  }
  meta.textContent = notes.join(" · ");
  if (answer.content || answer.reasoning) conversation.push(answer);
  else conversation.pop();
  poll();
}

function resizePrompt() {
  const prompt = $("prompt");
  styled(prompt, { height: "auto" });
  styled(prompt, { height: `${Math.min(prompt.scrollHeight + 2, 200)}px` });
}

$("composer").addEventListener("submit", (event) => { event.preventDefault(); send(); });
$("send").addEventListener("click", () => { if (controller) controller.abort(); });
$("prompt").addEventListener("input", resizePrompt);
$("prompt").addEventListener("keydown", (event) => {
  // Enter while an IME composes confirms the conversion, it does not send.
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  send();
});
$("clear").addEventListener("click", () => {
  chatEpoch += 1;
  controller?.abort();
  controller = null;
  setBusy(false);
  conversation.length = 0;
  $("messages").replaceChildren();
});

$("lang-button").addEventListener("click", () => {
  LANG = LANG === "en" ? "ja" : "en";
  try { localStorage.setItem(LANG_STORAGE, LANG); } catch { /* storage unavailable */ }
  numberFormats.clear();
  translatePage();
  poll();
});

translatePage();
readColors();
showTab(location.hash.slice(1));
setState("connecting", t("connecting"));
requestAnimationFrame(animate);
poll();
pollLogs();
