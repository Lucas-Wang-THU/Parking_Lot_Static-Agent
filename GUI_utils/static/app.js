/* global echarts, marked, DOMPurify */

const GEOM_BTN_LABEL = "更新平面图";

const state = {
  history: [],
  chart7: null,
  chart3m: null,
  chartClipTimeline: null,
  chartLotsCompare: null,
  chartRevenue: null,
  pricingZoneKey: "class_1",
  pricingCompareAllZones: false,
  geomObjectUrl: null,
  geomClip: null,
  geomSeq: 0,
  geomAbort: null,
  /** 首次加载后短时间内忽略 focus，避免与 init 里 refreshAll 连打 */
  refreshGuardUntil: 0,
  refreshDebounceTimer: null,
  selectingClip: false,
  /** 每次清空对话 +1；sendChat 若与发起时不一致则丢弃迟到响应 */
  chatEpoch: 0,
  chatWired: false,
  chatSending: false,
  mgmtHistory: [],
  nextChatTurn: 0,
  forecastDataLoaded: false,
  lastForecastPayload: null,
};

const LONG_REPLY_CHARS = 520;
const LONG_REPLY_LINES = 12;
const LS_PRICING_ZONE = "parkingPricingZone";
const LS_PRICING_COMPARE = "parkingCompareAllZones";
const LS_PRICING_VEHICLE = "parkingPricingVehicle";

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdownSafe(md) {
  const raw = String(md ?? "");
  if (typeof marked !== "undefined" && typeof DOMPurify !== "undefined") {
    try {
      if (typeof marked.setOptions === "function") {
        marked.setOptions({ breaks: true, mangle: false, headerIds: false });
      }
      const html = typeof marked.parse === "function" ? marked.parse(raw) : marked(raw);
      return DOMPurify.sanitize(html);
    } catch (_) {
      return escapeHtml(raw);
    }
  }
  return escapeHtml(raw).replace(/\n/g, "<br/>");
}

const MGMT_TOPIC_RE =
  /建议|管理方|管理建议|运营建议|经营性|经营|盈利|增收|给管理|对管理|对策|措施|改进|优化|风险|注意|管控|决策|管理层面|给运营|管理者|运维|应当|需要.*加强|建议.*可以|收入|定价|收费/i;

/** 用户是否在问「建议 / 管理 / 运营 / 经营」等（用于触发更宽的回复摘录） */
function userMentionsSuggestionTopic(userMsg) {
  if (!userMsg || typeof userMsg !== "string") return false;
  return /建议|管理方|管理建议|运营建议|经营性|经营|盈利|增收|给管理|对管理|对策|措施|改进意见|优化方案|注意事项|风险提示|给运营|管理层面|管理者|运维|管控|决策|应当如何|怎么做|有何意见|收入|定价|收费/i.test(
    userMsg.trim()
  );
}

function cleanMgmtExcerptBody(text) {
  if (!text || typeof text !== "string") return "";
  return text
    .replace(/^(\s*[-—]{3,}\s*\n)+/gm, "")
    .replace(/(\n\s*[-—]{3,}\s*)+$/g, "")
    .trim();
}

function isMeaningfulMgmtExcerpt(text) {
  const t = cleanMgmtExcerptBody(text);
  if (!t || t.length < 12) return false;
  if (/^[-—_\s.*#>`]+$/u.test(t)) return false;
  return /[\u4e00-\u9fff\w]/.test(t);
}

function parseMgmtHeadingTitle(line) {
  const t = line.trim();
  const hm = t.match(/^#{1,4}\s+(.+)$/);
  if (hm) return hm[1].trim();
  if (/^【[^】]+】$/.test(t)) return t;
  if (/^\*\*[^*]+\*\*\s*$/.test(t)) return t.replace(/^\*\*|\*\*$/g, "").trim();
  return null;
}

function isMgmtHeadingBreakLine(line, titleTest) {
  const lt = line.trim();
  if (/^#{1,4}\s/.test(lt)) return true;
  const bold = lt.match(/^\*\*([^*]+)\*\*\s*$/);
  if (bold && titleTest(bold[1].trim())) return true;
  return false;
}

/** 收集所有匹配标题的小节，取最有内容的一段（避免第一个空节只有 ---） */
function collectMgmtSectionsByHeading(text, titleTest) {
  if (!text || typeof text !== "string") return [];
  const lines = text.split("\n");
  const chunks = [];
  for (let i = 0; i < lines.length; i++) {
    const title = parseMgmtHeadingTitle(lines[i]);
    if (!title || !titleTest(title)) continue;
    const body = [];
    for (let j = i + 1; j < lines.length; j++) {
      if (isMgmtHeadingBreakLine(lines[j], titleTest)) break;
      body.push(lines[j]);
    }
    const chunk = cleanMgmtExcerptBody(body.join("\n"));
    if (isMeaningfulMgmtExcerpt(chunk)) chunks.push(chunk);
  }
  return chunks;
}

function pickBestMgmtChunk(chunks) {
  if (!chunks || !chunks.length) return "";
  return [...chunks].sort((a, b) => b.length - a.length)[0];
}

/** 窄标题：给管理方 / 运营建议等 */
function extractManagementSuggestions(text) {
  const kw = /管理建议|给管理方|管理方建议|对管理方|运营建议|给运营|经营性建议|经营建议|管理方的建议/;
  return pickBestMgmtChunk(collectMgmtSectionsByHeading(text, (title) => kw.test(title)));
}

/** 宽标题：建议 / 经营 / 管理方等 */
function extractManagementSuggestionsBroadHeading(text) {
  const titleHas =
    /建议|管理方|运营|经营性|经营|对策|措施|改进|优化|风险|注意|管控|决策|管理层面|给.*方|对.*方|盈利|增收|收入|定价/;
  return pickBestMgmtChunk(collectMgmtSectionsByHeading(text, (title) => titleHas.test(title)));
}

/** 无明确小标题时：摘录含关键词的连续段落 */
function extractManagementSuggestionsByParagraphs(text, maxParas = 12, maxChars = 6000) {
  if (!text || typeof text !== "string") return "";
  const paras = text.split(/\n{2,}/).map((p) => cleanMgmtExcerptBody(p)).filter(Boolean);
  const picked = paras.filter((p) => MGMT_TOPIC_RE.test(p) && p.length > 12);
  if (!picked.length) return "";
  let out = "";
  for (const p of picked.slice(0, maxParas)) {
    const next = out ? `${out}\n\n${p}` : p;
    if (next.length > maxChars) break;
    out = next;
  }
  return isMeaningfulMgmtExcerpt(out) ? out.trim() : "";
}

/** 用户明确要建议时：去掉工具调用痕迹后截取回复尾部（Agent 常把建议放在文末） */
function extractManagementSuggestionsTailFallback(text, maxChars = 6500) {
  if (!text || typeof text !== "string") return "";
  let s = text.replace(/```[\s\S]*?```/g, "").trim();
  const cut = s.search(/\n(?:#{1,3}\s|[-*]\s|\d+\.\s)/);
  if (cut > 80 && cut < s.length * 0.35) {
    s = s.slice(cut).trim();
  }
  if (s.length > maxChars) s = `${s.slice(0, maxChars)}\n…`;
  return isMeaningfulMgmtExcerpt(s) ? s : "";
}

/** 综合：多节标题 → 宽标题 → 段落 → 文末回退 */
function extractManagementSuggestionsForCard(userMessage, agentReply) {
  const reply = agentReply || "";
  const userOn = userMentionsSuggestionTopic(userMessage || "");
  const steps = [
    () => extractManagementSuggestions(reply),
    () => extractManagementSuggestionsBroadHeading(reply),
    () => (userOn ? extractManagementSuggestionsByParagraphs(reply) : ""),
    () => (userOn ? extractManagementSuggestionsTailFallback(reply) : ""),
  ];
  for (const fn of steps) {
    const chunk = cleanMgmtExcerptBody(fn());
    if (isMeaningfulMgmtExcerpt(chunk)) return { chunk, userOn };
  }
  return { chunk: "", userOn };
}

function generateMgmtId() {
  if (typeof crypto !== "undefined" && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `mgmt-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

function formatMgmtTime(iso) {
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleString("zh-CN", { hour12: false });
  } catch (_) {
    return iso;
  }
}

function renderMgmtTimeline() {
  const root = document.getElementById("mgmtTimeline");
  if (!root) return;
  root.replaceChildren();
  const items = [...state.mgmtHistory]
    .filter((entry) => isMeaningfulMgmtExcerpt(entry.excerptMd))
    .reverse();
  if (!items.length) {
    const p = document.createElement("p");
    p.className = "mgmt-timeline-empty";
    p.textContent =
      "暂无历史摘录。可提问如「提供一些经营性建议」；Agent 在「## 给管理方的建议」下分点回答后，摘录会显示在此。";
    root.appendChild(p);
    return;
  }
  items.forEach((entry, idx) => {
    const row = document.createElement("article");
    row.className = "mgmt-timeline-item";
    row.dataset.mgmtId = entry.id;

    const rail = document.createElement("div");
    rail.className = "mgmt-timeline-rail";
    const dot = document.createElement("span");
    dot.className = "mgmt-timeline-dot";
    rail.appendChild(dot);
    if (idx < items.length - 1) {
      const line = document.createElement("span");
      line.className = "mgmt-timeline-line";
      rail.appendChild(line);
    }

    const card = document.createElement("div");
    card.className = "mgmt-timeline-card";

    const meta = document.createElement("div");
    meta.className = "mgmt-timeline-meta";
    const time = document.createElement("span");
    time.className = "mgmt-timeline-time";
    time.textContent = formatMgmtTime(entry.at);
    meta.appendChild(time);
    if (entry.clip) {
      const tag = document.createElement("span");
      tag.className = "mgmt-timeline-tag";
      tag.textContent = entry.clip;
      meta.appendChild(tag);
    }
    if (entry.zoneKey) {
      const zt = document.createElement("span");
      zt.className = "mgmt-timeline-tag";
      zt.textContent = pricingZoneLabel(entry.zoneKey);
      meta.appendChild(zt);
    }

    const userP = document.createElement("p");
    userP.className = "mgmt-timeline-user";
    userP.innerHTML = `<strong>问：</strong>${escapeHtml(entry.userPreview || "—")}`;

    const excerpt = document.createElement("div");
    excerpt.className = "mgmt-timeline-excerpt msg-md msg-md-safe";
    excerpt.innerHTML = renderMarkdownSafe(entry.excerptMd || "");

    const actions = document.createElement("div");
    actions.className = "mgmt-timeline-actions";
    const jump = document.createElement("button");
    jump.type = "button";
    jump.className = "btn-link";
    jump.textContent = "定位到对话";
    jump.addEventListener("click", () => scrollChatToTurn(entry.chatTurnId));
    actions.appendChild(jump);

    card.appendChild(meta);
    card.appendChild(userP);
    card.appendChild(excerpt);
    card.appendChild(actions);
    row.appendChild(rail);
    row.appendChild(card);
    root.appendChild(row);
  });
}

async function persistMgmtHistory() {
  try {
    await fetch("/api/management_history", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ entries: state.mgmtHistory }),
    });
  } catch (e) {
    console.warn("[gui] persist mgmt history failed", e);
  }
}

async function loadMgmtHistoryFromServer() {
  try {
    const r = await fetch("/api/management_history", { cache: "no-store" });
    const d = await r.json();
    if (d.ok && Array.isArray(d.entries)) {
      state.mgmtHistory = d.entries.filter((e) => isMeaningfulMgmtExcerpt(e.excerptMd));
      renderMgmtTimeline();
    }
  } catch (e) {
    console.warn("[gui] load mgmt history failed", e);
  }
}

async function clearMgmtHistory() {
  state.mgmtHistory = [];
  renderMgmtTimeline();
  await persistMgmtHistory();
}

function exportMgmtHistoryJson() {
  const blob = new Blob(
    [JSON.stringify({ schema_version: 1, entries: state.mgmtHistory }, null, 2)],
    { type: "application/json" }
  );
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `management_suggestions_${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
}

async function pushMgmtHistoryEntry({ chatTurnId, userText, excerptMd, clip }) {
  const excerpt = cleanMgmtExcerptBody(excerptMd);
  if (!isMeaningfulMgmtExcerpt(excerpt)) return;
  const entry = {
    id: generateMgmtId(),
    at: new Date().toISOString(),
    chatTurnId,
    clip: clip || null,
    zoneKey: state.pricingZoneKey || "class_1",
    userPreview: String(userText || "").trim().slice(0, 120),
    excerptMd: excerpt,
  };
  state.mgmtHistory.push(entry);
  renderMgmtTimeline();
  await persistMgmtHistory();
  openAccordion("suggestions");
}

function scrollChatToTurn(turnId) {
  if (turnId == null) return;
  const el = document.querySelector(`[data-chat-turn="${turnId}"]`);
  if (el) {
    el.scrollIntoView({ behavior: "smooth", block: "center" });
    el.classList.add("msg-highlight-flash");
    window.setTimeout(() => el.classList.remove("msg-highlight-flash"), 1200);
  }
}

function openAccordion(name) {
  const el = document.querySelector(`details.dash-accordion[data-acc="${name}"]`);
  if (el) el.open = true;
}

function wireDashboardAccordions() {
  const expand = document.getElementById("btnAccExpandAll");
  const collapse = document.getElementById("btnAccCollapseAll");
  if (expand) {
    expand.addEventListener("click", () => {
      document.querySelectorAll("details.dash-accordion").forEach((d) => {
        d.open = true;
      });
      void ensureForecastChartsLoaded();
    });
  }
  if (collapse) {
    collapse.addEventListener("click", () => {
      document.querySelectorAll("details.dash-accordion").forEach((d) => {
        d.open = false;
      });
    });
  }
  document.querySelectorAll("details.dash-accordion").forEach((det) => {
    det.addEventListener("toggle", () => {
      if (det.open && det.dataset.acc === "forecast") {
        void ensureForecastChartsLoaded();
      }
      if (det.open && det.dataset.acc === "clip") {
        requestAnimationFrame(() => {
          state.chartClipTimeline?.resize();
          state.chartRevenue?.resize();
        });
      }
    });
  });
}

function updateClipAccPlaceholder(selectedClip) {
  const ph = document.getElementById("clipAccPlaceholder");
  const sec = document.getElementById("clipDashboardSection");
  if (!ph) return;
  if (selectedClip && sec && !sec.hidden) {
    ph.hidden = true;
  } else if (selectedClip) {
    ph.hidden = true;
  } else {
    ph.hidden = false;
    ph.textContent = "请先在「总览」或多场分析中选择停车场（DJI_*）。";
  }
}

function wireEndChatDialog() {
  const dlg = document.getElementById("endChatDialog");
  const btn = document.getElementById("btnEndChat");
  const cancel = document.getElementById("btnEndChatCancel");
  if (!dlg || !btn) return;
  btn.addEventListener("click", () => {
    if (typeof dlg.showModal === "function") dlg.showModal();
  });
  if (cancel) {
    cancel.addEventListener("click", () => dlg.close());
  }
  dlg.addEventListener("close", () => {
    if (dlg.returnValue === "chat-only") {
      resetChatConversation(false);
    } else if (dlg.returnValue === "chat-and-mgmt") {
      resetChatConversation(true);
    } else if (dlg.returnValue === "export") {
      exportMgmtHistoryJson();
      resetChatConversation(false);
    }
  });
}

function wireGeomLightbox() {
  const img = document.getElementById("geomImg");
  const dlg = document.getElementById("geomLightbox");
  const big = document.getElementById("geomLightboxImg");
  const close = document.getElementById("btnGeomLightboxClose");
  if (!img || !dlg || !big) return;
  img.addEventListener("click", () => {
    if (!img.src || img.hidden) return;
    big.src = img.src;
    if (typeof dlg.showModal === "function") dlg.showModal();
  });
  if (close) close.addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", (e) => {
    if (e.target === dlg) dlg.close();
  });
}

async function ensureForecastChartsLoaded() {
  const acc = document.querySelector('details.dash-accordion[data-acc="forecast"]');
  if (acc && !acc.open) return;
  if (state.forecastDataLoaded && state.lastForecastPayload) {
    applyForecast(state.lastForecastPayload);
    return;
  }
  try {
    const fc = await fetchForecast();
    state.lastForecastPayload = fc;
    state.forecastDataLoaded = true;
    applyForecast(fc);
  } catch (e) {
    setHint(document.getElementById("forecastHint"), String(e), true);
  }
}

function fmtMgmtNumber(x, maxDecimals = 4) {
  if (x == null || x === "" || Number.isNaN(Number(x))) return "—";
  let s = Number(x).toFixed(maxDecimals);
  if (s.includes(".")) s = s.replace(/\.?0+$/, "");
  return s || "0";
}

function makeMgmtMetricChip(label, value, title) {
  const chip = document.createElement("div");
  chip.className = "mgmt-metric-chip";
  if (title) chip.title = title;
  const lab = document.createElement("span");
  lab.className = "mgmt-metric-chip-label";
  lab.textContent = label;
  const val = document.createElement("span");
  val.className = "mgmt-metric-chip-value";
  val.textContent = value;
  chip.appendChild(lab);
  chip.appendChild(val);
  return chip;
}

/** 将 /api/management_suggestions 结果渲染为指标条 + 分条建议卡片 */
function renderManagementToolSuggestionsInto(el, data) {
  el.replaceChildren();
  if (!data.ok) {
    const p = document.createElement("p");
    p.className = "mgmt-muted";
    p.textContent = data.error || "工具不可用";
    el.appendChild(p);
    return;
  }

  const bo = data.based_on && typeof data.based_on === "object" ? data.based_on : null;
  const sugs = Array.isArray(data.suggestions) ? data.suggestions : [];

  if (bo && bo.ok && typeof bo.n_forecast_steps === "number" && bo.n_forecast_steps > 0) {
    const strip = document.createElement("div");
    strip.className = "mgmt-metrics-strip";
    strip.setAttribute("role", "group");
    strip.setAttribute("aria-label", "当前 clip 测试集误差摘要");
    if (bo.clip) {
      strip.appendChild(
        makeMgmtMetricChip("停车场 clip", String(bo.clip), "当前会话所选 clip")
      );
    }
    strip.appendChild(
      makeMgmtMetricChip(
        "预测步数",
        String(bo.n_forecast_steps),
        "参与统计的 forecast 步数"
      )
    );
    strip.appendChild(
      makeMgmtMetricChip("平均绝对误差", fmtMgmtNumber(bo.mean_abs_error), "Mean absolute error")
    );
    strip.appendChild(
      makeMgmtMetricChip("绝对误差中位数", fmtMgmtNumber(bo.median_abs_error), "Median absolute error")
    );
    strip.appendChild(makeMgmtMetricChip("P90 绝对误差", fmtMgmtNumber(bo.p90_abs_error), "90th percentile |error|"));
    strip.appendChild(makeMgmtMetricChip("最大绝对误差", fmtMgmtNumber(bo.max_abs_error), "Max |error|"));
    const bias = bo.mean_signed_error_pred_minus_actual;
    strip.appendChild(
      makeMgmtMetricChip(
        "偏差(预−实)",
        fmtMgmtNumber(bias),
        "正值表示模型整体偏高；负值表示偏低"
      )
    );
    el.appendChild(strip);
  } else if (bo && bo.ok && bo.n_forecast_steps === 0) {
    const callout = document.createElement("div");
    callout.className = "mgmt-callout mgmt-callout--note";
    const t = document.createElement("p");
    t.className = "mgmt-callout-text";
    t.textContent =
      bo.note ||
      "当前附加的预测结果中暂无该停车场的匹配窗口；附加含该 clip 的 run 或更换停车场后再看工具建议。";
    callout.appendChild(t);
    el.appendChild(callout);
  }

  if (!sugs.length) {
    const p = document.createElement("p");
    p.className = "mgmt-muted";
    p.textContent = "暂无规则建议。";
    el.appendChild(p);
    return;
  }

  const list = document.createElement("div");
  list.className = "mgmt-suggest-list";
  list.setAttribute("role", "list");
  sugs.forEach((raw, i) => {
    const row = document.createElement("article");
    row.className = "mgmt-suggest-item";
    row.setAttribute("role", "listitem");
    const idx = document.createElement("span");
    idx.className = "mgmt-suggest-idx";
    idx.setAttribute("aria-hidden", "true");
    idx.textContent = String(i + 1);
    const body = document.createElement("p");
    body.className = "mgmt-suggest-text";
    body.textContent = String(raw);
    row.appendChild(idx);
    row.appendChild(body);
    list.appendChild(row);
  });
  el.appendChild(list);
}

async function refreshManagementToolSuggestions() {
  const el = document.getElementById("mgmtFromTool");
  if (!el) return;
  try {
    const sess = await fetchSession();
    const clip = sess.ok && sess.session && sess.session.selected_clip ? sess.session.selected_clip : null;
    const r = await fetch("/api/management_suggestions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clip }),
    });
    const data = await r.json();
    renderManagementToolSuggestionsInto(el, data);
  } catch (e) {
    el.replaceChildren();
    const p = document.createElement("p");
    p.className = "mgmt-muted";
    p.textContent = String(e);
    el.appendChild(p);
  }
}

function renderAgentSuggestionsCard(d, selectedClip) {
  const ul = document.getElementById("agentSuggestList");
  const note = document.getElementById("agentSuggestPredNote");
  const meta = document.getElementById("agentSuggestCsvMeta");
  const grid = document.getElementById("agentSuggestCsvGrid");
  if (!ul || !meta || !grid) return;
  ul.replaceChildren();
  if (!d || !d.ok) {
    const li = document.createElement("li");
    li.className = "agent-suggest-muted";
    li.textContent = (d && d.error) || "建议不可用";
    ul.appendChild(li);
    if (note) {
      note.textContent = "";
      note.hidden = true;
    }
    meta.textContent = "—";
    grid.replaceChildren();
    return;
  }
  const lines = [
    ...(d.prediction_followups || []),
    ...(d.compliance_notes || []),
    ...(d.pricing_notes || []),
  ];
  if (!lines.length) {
    const li = document.createElement("li");
    li.className = "agent-suggest-muted";
    li.textContent = "暂无工具建议（可先选择停车场并附加预测 run）。";
    ul.appendChild(li);
  } else {
    for (const t of lines) {
      const li = document.createElement("li");
      li.textContent = t;
      ul.appendChild(li);
    }
  }
  if (note) {
    if (d.prediction_note) {
      note.textContent = d.prediction_note;
      note.hidden = false;
    } else {
      note.textContent = "";
      note.hidden = true;
    }
  }
  const lots = d.csv_lots || [];
  const total = d.csv_n_lots_total != null ? d.csv_n_lots_total : lots.length;
  const shown = d.csv_n_lots_shown != null ? d.csv_n_lots_shown : lots.length;
  if (d.csv_note && !lots.length) {
    meta.textContent = d.csv_note;
  } else {
    const om = d.csv_overall_mean_vehicle_count != null ? ` · 全库均值 ${d.csv_overall_mean_vehicle_count}` : "";
    const more =
      total > shown
        ? ` · 另有 ${total - shown} 场未列入（可在上方「多停车场 CSV 分析」对比图中查看全部并点击选场）`
        : "";
    meta.textContent = `共 ${total} 场，本列表展示 ${shown} 场（按均值降序）${om}${more}`;
  }
  grid.replaceChildren();
  for (const row of lots) {
    const cell = document.createElement("button");
    cell.type = "button";
    cell.className = "csv-mini";
    cell.title = `${row.clip} — 均值 ${row.mean_vehicle_count}，5s 样本 ${row.n_samples_5s}；点击设为当前停车场`;
    if (selectedClip && row.clip === selectedClip) {
      cell.classList.add("csv-mini-current");
      cell.setAttribute("aria-current", "true");
    } else {
      cell.removeAttribute("aria-current");
    }
    cell.addEventListener("click", () => {
      void selectParkingLotFromGui(row.clip);
    });
    const id = document.createElement("span");
    id.className = "csv-mini-id";
    id.textContent = row.clip;
    const mu = document.createElement("span");
    mu.className = "csv-mini-mu";
    mu.textContent = `μ ${row.mean_vehicle_count}`;
    const n = document.createElement("span");
    n.className = "csv-mini-n";
    n.textContent = `${row.n_samples_5s} 点`;
    cell.appendChild(id);
    cell.appendChild(mu);
    cell.appendChild(n);
    grid.appendChild(cell);
  }
}

async function refreshAgentSuggestionsCard() {
  const ul = document.getElementById("agentSuggestList");
  const meta = document.getElementById("agentSuggestCsvMeta");
  const grid = document.getElementById("agentSuggestCsvGrid");
  if (!ul || !meta || !grid) return;
  let clip = null;
  try {
    const sess = await fetchSession();
    clip = sess.ok && sess.session && sess.session.selected_clip ? sess.session.selected_clip : null;
  } catch (_) {
    clip = null;
  }
  try {
    const r = await fetch("/api/agent_suggestions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        clip,
        include_compliance: true,
        max_csv_lots: 120,
        include_pricing: true,
        compare_all_zones: !!state.pricingCompareAllZones,
      }),
    });
    const d = await r.json();
    renderAgentSuggestionsCard(d, clip);
  } catch (e) {
    renderAgentSuggestionsCard({ ok: false, error: String(e) }, clip);
  }
}

function isLongReply(text) {
  if (!text) return false;
  const lines = text.split("\n").length;
  return text.length > LONG_REPLY_CHARS || lines > LONG_REPLY_LINES;
}

async function selectParkingLotFromGui(clip) {
  const c = String(clip || "").trim();
  if (!c) return;
  const errEl = document.getElementById("analyzeSelectErr");
  if (errEl) {
    errEl.hidden = true;
    errEl.textContent = "";
  }
  if (state.selectingClip) return;
  state.selectingClip = true;
  try {
    const r = await fetch("/api/select_parking_lot", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clip: c }),
    });
    const j = await r.json();
    if (!j.ok) {
      if (errEl) {
        errEl.textContent = j.error || "无法选择该停车场";
        errEl.hidden = false;
      }
      return;
    }
    if (errEl) {
      errEl.textContent = "";
      errEl.hidden = true;
    }
    await refreshAll();
  } catch (e) {
    if (errEl) {
      errEl.textContent = String(e);
      errEl.hidden = false;
    }
  } finally {
    state.selectingClip = false;
  }
}

function pricingZoneLabel(key) {
  const m = { class_1: "一类", class_2: "二类", class_3: "三类" };
  return m[key] || key || "—";
}

function readPricingPrefsFromStorage() {
  try {
    const z = localStorage.getItem(LS_PRICING_ZONE);
    if (z && ["class_1", "class_2", "class_3"].includes(z)) {
      state.pricingZoneKey = z;
    }
    const cmp = localStorage.getItem(LS_PRICING_COMPARE);
    state.pricingCompareAllZones = cmp === "1" || cmp === "true";
    const veh = localStorage.getItem(LS_PRICING_VEHICLE);
    if (veh === "small" || veh === "large") {
      state.pricingVehicleClass = veh;
    } else {
      state.pricingVehicleClass = "small";
    }
  } catch (_) {
    state.pricingZoneKey = "class_1";
    state.pricingCompareAllZones = false;
    state.pricingVehicleClass = "small";
  }
}

function applyPricingControlsToDom() {
  const sel = document.getElementById("pricingZoneSelect");
  const veh = document.getElementById("pricingVehicleSelect");
  const cmp = document.getElementById("pricingCompareAllZones");
  if (sel) sel.value = state.pricingZoneKey || "class_1";
  if (veh) veh.value = state.pricingVehicleClass || "small";
  if (cmp) cmp.checked = !!state.pricingCompareAllZones;
}

async function syncPricingZoneToServer() {
  try {
    await fetch("/api/set_pricing_zone", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        zone_key: state.pricingZoneKey,
        vehicle_class: state.pricingVehicleClass || "small",
      }),
    });
  } catch (_) {
    /* ignore */
  }
}

async function onPricingControlsChanged() {
  const sel = document.getElementById("pricingZoneSelect");
  const veh = document.getElementById("pricingVehicleSelect");
  const cmp = document.getElementById("pricingCompareAllZones");
  if (sel) state.pricingZoneKey = sel.value || "class_1";
  if (veh) state.pricingVehicleClass = veh.value || "small";
  if (cmp) state.pricingCompareAllZones = !!cmp.checked;
  try {
    localStorage.setItem(LS_PRICING_ZONE, state.pricingZoneKey);
    localStorage.setItem(LS_PRICING_COMPARE, state.pricingCompareAllZones ? "1" : "0");
    localStorage.setItem(LS_PRICING_VEHICLE, state.pricingVehicleClass);
  } catch (_) {
    /* ignore */
  }
  await syncPricingZoneToServer();
  const sess = await fetchSession();
  const clip = sess.ok && sess.session ? sess.session.selected_clip : null;
  await loadRevenuePanel(clip);
  await refreshAgentSuggestionsCard();
}

function wirePricingControls() {
  readPricingPrefsFromStorage();
  applyPricingControlsToDom();
  void syncPricingZoneToServer();
  ["pricingZoneSelect", "pricingVehicleSelect", "pricingCompareAllZones"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", () => void onPricingControlsChanged());
  });
}

function ensureRevenueChart() {
  if (!window.echarts) return;
  const el = document.getElementById("chartRevenue");
  if (!el) return;
  if (!state.chartRevenue) state.chartRevenue = echarts.init(el, null, { renderer: "canvas" });
}

function renderRevenueChart(data) {
  ensureRevenueChart();
  if (!state.chartRevenue) return;
  const hist = data.historical || {};
  const series = hist.series || [];
  const cats = series.map((p) => {
    const w = p.wall_datetime || "";
    return w.length >= 16 ? w.slice(5, 16) : w;
  });
  const counts = series.map((p) => p.vehicle_count);
  let cum = 0;
  const cumRev = series.map((p) => {
    cum += Number(p.increment_cny) || 0;
    return Math.round(cum * 100) / 100;
  });

  const opt = baseChartOption();
  opt.legend = { data: ["车辆数", "累计收入(元)"], textStyle: { color: "#8b9cb3" }, top: 0 };
  opt.grid = { left: 52, right: 52, top: 36, bottom: 44 };
  opt.xAxis.data = cats;
  opt.yAxis = [
    {
      type: "value",
      name: "辆",
      nameTextStyle: { color: "#8b9cb3", fontSize: 11 },
      splitLine: { lineStyle: { color: "rgba(255,255,255,0.06)" } },
      axisLabel: { color: "#8b9cb3" },
    },
    {
      type: "value",
      name: "元",
      nameTextStyle: { color: "#8b9cb3", fontSize: 11 },
      splitLine: { show: false },
      axisLabel: { color: "#8b9cb3" },
    },
  ];
  opt.series = [
    {
      name: "车辆数",
      type: "line",
      smooth: 0.25,
      showSymbol: counts.length <= 80,
      data: counts,
      lineStyle: { width: 2, color: "#3dd6c3" },
      yAxisIndex: 0,
    },
    {
      name: "累计收入(元)",
      type: "line",
      smooth: 0.25,
      showSymbol: false,
      data: cumRev,
      lineStyle: { width: 2, color: "#f0b429" },
      yAxisIndex: 1,
    },
  ];

  if (data.by_zone && state.pricingCompareAllZones) {
    const bz = data.by_zone;
    const names = ["一类", "二类", "三类"];
    const keys = ["class_1", "class_2", "class_3"];
    const dailyLine = keys.map((k, i) => ({
      name: `${names[i]}日均`,
      type: "line",
      showSymbol: false,
      data: cats.map(() => (bz[k] && bz[k].daily_avg_revenue_cny) || 0),
      lineStyle: { width: 1, type: "dashed" },
      yAxisIndex: 1,
    }));
    opt.series.push(...dailyLine);
  }

  state.chartRevenue.setOption(opt, true);
  try {
    state.chartRevenue.resize();
  } catch (_) {
    /* ignore */
  }
}

async function loadRevenuePanel(clip) {
  const kpi = document.getElementById("revenueKpi");
  const errEl = document.getElementById("revenueErr");
  if (!kpi) return;
  if (!clip) {
    kpi.textContent = "请选择停车场后查看收入估算。";
    if (errEl) {
      errEl.hidden = true;
      errEl.textContent = "";
    }
    ensureRevenueChart();
    state.chartRevenue?.setOption({ xAxis: { data: [] }, series: [] }, true);
    return;
  }
  kpi.textContent = "计算中…";
  if (errEl) {
    errEl.hidden = true;
    errEl.textContent = "";
  }
  const qs = new URLSearchParams({
    clip,
    zone_key: state.pricingZoneKey || "class_1",
    vehicle_class: state.pricingVehicleClass || "small",
    compare_all_zones: state.pricingCompareAllZones ? "1" : "0",
    max_series_points: "400",
  });
  try {
    const r = await fetch(`/api/revenue_estimate?${qs.toString()}`, { cache: "no-store" });
    const d = await r.json();
    if (!d.ok) {
      kpi.textContent = "—";
      if (errEl) {
        errEl.textContent = d.error || "收入估算失败";
        errEl.hidden = false;
      }
      return;
    }
    const hist = d.historical || {};
    const pred = d.prediction || {};
    const zname = d.zone_name_zh || pricingZoneLabel(d.zone_key);
    let txt = `【${clip}】${zname} · 历史日均 ${hist.daily_avg_revenue_cny ?? "—"} 元`;
    txt += `（总 ${hist.total_revenue_cny ?? "—"} 元，白天占比 ${hist.day_revenue_share_pct ?? "—"}%）`;
    if (pred.ok) {
      const pd = (pred.predicted || {}).daily_avg_revenue_cny;
      const ad = (pred.actual || {}).daily_avg_revenue_cny;
      txt += ` · 预测日均 ${pd} 元 vs 实测 ${ad} 元`;
    } else if (pred.error) {
      txt += ` · ${pred.error}`;
    }
    if (d.by_zone && state.pricingCompareAllZones) {
      const parts = ["class_1", "class_2", "class_3"].map((k) => {
        const row = d.by_zone[k] || {};
        return `${row.zone_name_zh || pricingZoneLabel(k)} ${row.daily_avg_revenue_cny}元/日`;
      });
      txt += ` · 三区：${parts.join(" · ")}`;
    }
    kpi.textContent = txt;
    renderRevenueChart(d);
  } catch (e) {
    kpi.textContent = "—";
    if (errEl) {
      errEl.textContent = String(e);
      errEl.hidden = false;
    }
  }
}

function updateSessionPill(sess) {
  const pill = document.getElementById("sessionPill");
  if (!sess) {
    pill.textContent = "—";
    pill.title = "";
    return;
  }
  const pdir = sess.prediction_run_dir || "—";
  const clip = sess.selected_clip || "";
  const zone = pricingZoneLabel(sess.pricing_zone_key || state.pricingZoneKey);
  pill.textContent = clip
    ? `预测: ${pdir} · ${clip} · ${zone}`
    : `预测目录: ${pdir} · ${zone}`;
  pill.title = `prediction_run_dir:\n${pdir}\nselected_clip:\n${clip || "(未选停车场)"}\npricing_zone:\n${sess.pricing_zone_key || state.pricingZoneKey}`;
}

function revokeGeomObjectUrl() {
  if (state.geomObjectUrl) {
    URL.revokeObjectURL(state.geomObjectUrl);
    state.geomObjectUrl = null;
  }
}

async function applySessionToGui(sess) {
  if (sess && sess.pricing_zone_key) {
    state.pricingZoneKey = sess.pricing_zone_key;
  }
  if (sess && sess.pricing_vehicle_class) {
    state.pricingVehicleClass = sess.pricing_vehicle_class;
  }
  applyPricingControlsToDom();
  updateSessionPill(sess);
  const sec = document.getElementById("clipDashboardSection");
  if (sess && sess.selected_clip) {
    await loadClipDashboard(sess.selected_clip);
    await loadClipTimelineChart(sess.selected_clip);
    await refreshParkingGeometryPanel(sess.selected_clip);
    updateClipAccPlaceholder(sess.selected_clip);
  } else {
    sec.hidden = true;
    updateClipAccPlaceholder(null);
    disposeClipTimelineChart();
    revokeGeomObjectUrl();
    const img = document.getElementById("geomImg");
    if (img) {
      img.hidden = true;
      img.removeAttribute("src");
    }
  }
}

async function fetchClipSummary(clip) {
  const q = clip ? `?clip=${encodeURIComponent(clip)}` : "";
  const r = await fetch(`/api/clip_summary${q}`);
  return r.json();
}

function fmtDashNum(x, digits = 1) {
  if (x == null || x === "" || Number.isNaN(Number(x))) return "—";
  const n = Number(x);
  return n.toFixed(digits);
}

function renderClipDashboard(doc) {
  const sec = document.getElementById("clipDashboardSection");
  const title = document.getElementById("clipDashboardTitle");
  const sub = document.getElementById("clipDashboardSub");
  const body = document.getElementById("clipDashboardBody");
  sec.hidden = false;

  if (!doc.ok) {
    title.textContent = "停车场数据";
    sub.textContent = doc.clip ? String(doc.clip) : "";
    body.innerHTML = `<p class="dash-err">${escapeHtml(doc.error || "无法加载 clip 摘要")}</p>`;
    return;
  }

  title.textContent = `当前停车场 · ${doc.clip}`;
  const nSamples = doc.n_samples ?? 0;
  sub.textContent = [doc.file ? "已加载摘要" : "", `${nSamples} 个时间点`].filter(Boolean).join(" · ");

  const s = doc.summary || {};
  const lot = doc.lot || {};
  const hint = doc.analysis_hint || {};
  const meta = doc.meta || {};
  body.replaceChildren();

  if (!nSamples) {
    const empty = document.createElement("p");
    empty.className = "analyze-placeholder";
    empty.textContent = "该停车场暂无时间样本。";
    body.appendChild(empty);
    return;
  }

  const tiles = document.createElement("div");
  tiles.className = "dash-tiles";
  function addTile(label, value, subline) {
    const d = document.createElement("div");
    d.className = "dash-tile";
    const lab = document.createElement("span");
    lab.className = "dash-tile-label";
    lab.textContent = label;
    const val = document.createElement("span");
    val.className = "dash-tile-value";
    val.textContent = value;
    d.appendChild(lab);
    d.appendChild(val);
    if (subline) {
      const su = document.createElement("span");
      su.className = "dash-tile-sub";
      su.textContent = subline;
      d.appendChild(su);
    }
    tiles.appendChild(d);
  }
  addTile("车辆数 · 最小", fmtDashNum(s.vehicle_count_min, 1));
  addTile("车辆数 · 最大", fmtDashNum(s.vehicle_count_max, 1));
  addTile("车辆数 · 平均", fmtDashNum(s.vehicle_count_mean, 2), "核心指标");
  addTile("时间点数", String(nSamples), "5s 网格样本");
  body.appendChild(tiles);

  const range = document.createElement("p");
  range.className = "dash-range";
  const t0 = s.wall_datetime_first || "—";
  const t1 = s.wall_datetime_last || "—";
  const rStrong = document.createElement("strong");
  rStrong.style.color = "var(--text)";
  rStrong.textContent = "覆盖时段 ";
  range.appendChild(rStrong);
  range.appendChild(document.createTextNode(`${String(t0)} → ${String(t1)}`));
  body.appendChild(range);

  const slots = Number(lot.total_slots);
  const meanVc = Number(s.vehicle_count_mean);
  if (lot.total_slots != null && lot.total_slots !== "" && !Number.isNaN(slots) && slots > 0 && !Number.isNaN(meanVc)) {
    const occ = document.createElement("div");
    occ.className = "dash-occ";
    const pct = Math.min(100, Math.round((meanVc / slots) * 100));
    occ.innerHTML = `<div class="dash-occ-title">平均车辆数相对总车位（示意占用强度）</div>
      <div class="dash-occ-track" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100">
        <div class="dash-occ-fill" style="width:${pct}%"></div>
      </div>
      <div class="dash-occ-meta">约 ${pct}% 刻度 · 均值 ${fmtDashNum(meanVc, 2)} / ${slots} 位</div>`;
    body.appendChild(occ);
  }

  const metaRow = document.createElement("div");
  metaRow.className = "dash-meta-row";
  const bits = [];
  if (meta.sampling_interval_s != null && meta.sampling_interval_s !== "") {
    bits.push(`采样间隔 ${meta.sampling_interval_s}s`);
  }
  if (s.sample_grid_s_first != null || s.sample_grid_s_last != null) {
    bits.push(`网格 ${s.sample_grid_s_first ?? "—"}→${s.sample_grid_s_last ?? "—"}s`);
  }
  if (lot.total_slots != null && lot.total_slots !== "") {
    bits.push(`总车位 ${lot.total_slots}`);
  }
  metaRow.textContent = bits.join(" · ");
  if (bits.length) body.appendChild(metaRow);

  const badges = document.createElement("div");
  badges.className = "dash-badges";
  if (hint.per_slot_timeline_in_llm_json !== undefined) {
    const b = document.createElement("span");
    b.className = `dash-badge${hint.per_slot_timeline_in_llm_json ? " dash-badge-ok" : ""}`;
    b.textContent = hint.per_slot_timeline_in_llm_json ? "含分车位时间线" : "无分车位时间线";
    badges.appendChild(b);
  }
  if (hint.total_slots_in_lot != null && hint.total_slots_in_lot !== "") {
    const b = document.createElement("span");
    b.className = "dash-badge";
    b.textContent = `提示车位 ${hint.total_slots_in_lot}`;
    badges.appendChild(b);
  }
  if (hint.for_berth_level_compliance) {
    const b = document.createElement("span");
    b.className = "dash-badge";
    b.textContent = String(hint.for_berth_level_compliance);
    b.title = b.textContent;
    badges.appendChild(b);
  }
  if (badges.children.length) body.appendChild(badges);
}

function disposeClipTimelineChart() {
  if (state.chartClipTimeline) {
    try {
      state.chartClipTimeline.dispose();
    } catch (_) {
      /* ignore */
    }
    state.chartClipTimeline = null;
  }
  const meta = document.getElementById("clipTimelineMeta");
  if (meta) meta.textContent = "";
}

async function fetchClipTimeseriesChart(clip, maxPoints) {
  const r = await fetch(
    `/api/clip_timeseries_chart?clip=${encodeURIComponent(clip)}&max_points=${maxPoints}`,
    { cache: "no-store" }
  );
  const j = await r.json().catch(() => ({}));
  if (!r.ok) {
    return { ok: false, error: j.error || `HTTP ${r.status}` };
  }
  return j;
}

function applyClipTimelineChart(data) {
  const meta = document.getElementById("clipTimelineMeta");
  const title = document.getElementById("clipTimelineTitle");
  if (title) {
    title.textContent = data.ok && data.clip ? `车辆数 — 时间 · ${data.clip}` : "车辆数 — 时间（LLM_data）";
  }
  if (!window.echarts) {
    if (meta) meta.textContent = "ECharts 未加载";
    return;
  }
  const el = document.getElementById("chartClipTimeline");
  if (!el) return;
  if (!state.chartClipTimeline) {
    state.chartClipTimeline = echarts.init(el, null, { renderer: "canvas" });
  }

  if (!data.ok) {
    if (meta) meta.textContent = data.error || "—";
    state.chartClipTimeline.setOption(
      {
        backgroundColor: "transparent",
        title: {
          text: data.error || "无数据",
          left: "center",
          top: "42%",
          textStyle: { color: "#8b9cb3", fontSize: 13 },
        },
        xAxis: { show: false },
        yAxis: { show: false },
        series: [],
      },
      true
    );
    return;
  }

  const pts = data.points || [];
  const xs = pts.map((p) => {
    const w = String(p.wall_datetime || "").trim();
    return w.length > 16 ? w.slice(5, 16) : w || "—";
  });
  const ys = pts.map((p) => Number(p.vehicle_count));
  const sub = data.subsampled_uniform ? "均匀抽样" : "未抽样";
  if (meta) {
    meta.textContent = `返回 ${data.n_returned}/${data.n_matched} 点 · ${sub} · max_points=${data.max_points}`;
  }

  state.chartClipTimeline.setOption(
    {
      backgroundColor: "transparent",
      textStyle: { color: "#e8edf4", fontFamily: "Segoe UI, system-ui, sans-serif" },
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(22, 29, 39, 0.95)",
        borderColor: "rgba(255,255,255,0.12)",
        textStyle: { color: "#e8edf4" },
        formatter(params) {
          if (!params || !params.length) return "";
          const i = params[0].dataIndex;
          const row = pts[i] || {};
          const wd = row.wall_datetime || xs[i] || "—";
          const v = row.vehicle_count ?? params[0].value;
          const sg = row.sample_grid_s != null ? `<br/>sample_grid_s: ${row.sample_grid_s}` : "";
          return `${wd}<br/><b>vehicle_count</b>: ${v}${sg}`;
        },
      },
      grid: { left: 50, right: 20, top: 36, bottom: 52 },
      xAxis: {
        type: "category",
        boundaryGap: false,
        data: xs,
        axisLine: { lineStyle: { color: "rgba(255,255,255,0.15)" } },
        axisLabel: { color: "#8b9cb3", rotate: 32, fontSize: 9 },
      },
      yAxis: {
        type: "value",
        name: "辆",
        nameTextStyle: { color: "#8b9cb3", fontSize: 11 },
        splitLine: { lineStyle: { color: "rgba(255,255,255,0.06)" } },
        axisLabel: { color: "#8b9cb3" },
        min: "dataMin",
      },
      series: [
        {
          name: "vehicle_count",
          type: "line",
          smooth: 0.25,
          showSymbol: pts.length <= 64,
          symbolSize: 5,
          lineStyle: { width: 2.2, color: "#7eb8ff" },
          itemStyle: { color: "#a8d4ff" },
          areaStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: "rgba(126, 184, 255, 0.35)" },
              { offset: 1, color: "rgba(126, 184, 255, 0.03)" },
            ]),
          },
          data: ys,
        },
      ],
      animationDurationUpdate: 500,
    },
    true
  );
}

async function loadClipTimelineChart(clip) {
  if (!clip) {
    disposeClipTimelineChart();
    return;
  }
  try {
    const data = await fetchClipTimeseriesChart(clip, 420);
    applyClipTimelineChart(data);
  } catch (e) {
    applyClipTimelineChart({ ok: false, error: String(e) });
  }
}

function setGeomError(msg) {
  const el = document.getElementById("geomError");
  const hint = document.getElementById("geomHint");
  if (!el) return;
  if (msg) {
    el.textContent = msg;
    el.hidden = false;
    if (hint) hint.hidden = true;
  } else {
    el.textContent = "";
    el.hidden = true;
    if (hint) hint.hidden = false;
  }
}

async function renderParkingGeometryPng(clip, relativeTimeS) {
  const img = document.getElementById("geomImg");
  const btn = document.getElementById("btnGeomRender");
  if (!img) return;

  const mySeq = ++state.geomSeq;
  if (state.geomAbort) {
    try {
      state.geomAbort.abort();
    } catch (_) {
      /* ignore */
    }
  }
  const ac = new AbortController();
  state.geomAbort = ac;

  if (btn) {
    btn.disabled = true;
    btn.textContent = "生成中…";
  }
  setGeomError("");
  const qs = new URLSearchParams({ clip: String(clip) });
  const n = Number(relativeTimeS);
  if (relativeTimeS !== "" && relativeTimeS != null && !Number.isNaN(n)) {
    qs.set("relative_time_s", String(n));
  }
  const url = `/api/parking_geometry_viz.png?${qs.toString()}`;
  try {
    const r = await fetch(url, { cache: "no-store", signal: ac.signal });
    if (mySeq !== state.geomSeq) return;
    const ct = r.headers.get("Content-Type") || "";
    if (!r.ok) {
      let msg = `HTTP ${r.status}`;
      if (ct.includes("application/json")) {
        try {
          const j = await r.json();
          if (j.error) msg = j.error;
        } catch (_) {
          /* ignore */
        }
      } else {
        try {
          const t = await r.text();
          if (t) msg = t.slice(0, 200);
        } catch (_) {
          /* ignore */
        }
      }
      img.hidden = true;
      revokeGeomObjectUrl();
      setGeomError(msg);
      return;
    }
    revokeGeomObjectUrl();
    const blob = await r.blob();
    if (mySeq !== state.geomSeq) return;
    state.geomObjectUrl = URL.createObjectURL(blob);
    img.src = state.geomObjectUrl;
    img.hidden = false;
  } catch (e) {
    if (e && e.name === "AbortError") return;
    img.hidden = true;
    revokeGeomObjectUrl();
    setGeomError(String(e));
  } finally {
    if (state.geomAbort === ac) {
      state.geomAbort = null;
    }
    if (mySeq === state.geomSeq && btn) {
      btn.disabled = false;
      btn.textContent = GEOM_BTN_LABEL;
    }
  }
}

async function refreshParkingGeometryPanel(clip) {
  state.geomClip = clip;
  const input = document.getElementById("geomTimeInput");
  const chips = document.getElementById("geomQuickPick");
  const hint = document.getElementById("geomHint");
  const timeMaxEl = document.getElementById("geomTimeMax");
  if (!input || !chips) return;

  chips.replaceChildren();
  setGeomError("");
  if (timeMaxEl) {
    timeMaxEl.textContent = "";
    timeMaxEl.hidden = true;
  }
  input.removeAttribute("max");

  try {
    const r = await fetch(`/api/parking_geometry_suggestions?clip=${encodeURIComponent(clip)}`, {
      cache: "no-store",
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok || !data.ok) {
      input.value = "400";
      await renderParkingGeometryPng(clip, input.value);
      setGeomError(data.error || `建议接口失败 (${r.status})`);
      return;
    }

    const mTest = data.max_relative_time_s_test;
    const mLlm = data.max_sample_grid_s_llm;
    if (timeMaxEl) {
      const bits = [];
      if (mTest != null && !Number.isNaN(Number(mTest))) {
        bits.push(`测试集预测时间轴：<strong>relative_time_s 最大 ${Number(mTest)}</strong>`);
      }
      if (mLlm != null && !Number.isNaN(Number(mLlm))) {
        bits.push(`LLM 时间线：<strong>sample_grid_s 最大 ${Number(mLlm)}</strong>`);
      }
      if (bits.length) {
        timeMaxEl.innerHTML = `时间上限 · ${bits.join(" · ")}`;
        timeMaxEl.hidden = false;
      }
    }
    const numericBounds = [mTest, mLlm].map((x) => Number(x)).filter((x) => !Number.isNaN(x));
    if (numericBounds.length) {
      input.setAttribute("max", String(Math.max(...numericBounds)));
    }

    if (hint) {
      hint.textContent = data.has_predictions
        ? "已检测到 test_predictions_llm.json：可选下方高 |误差| 时刻，或填写与 timeseries 对齐的 relative_time_s。"
        : "未检测到当前会话预测目录下的 test_predictions_llm.json：平面图仍为泊位与静态车辆几何；附加 run 后点「刷新」。";
    }

    const sugg = data.suggestions || [];
    for (const row of sugg) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "geom-chip";
      const ae = row.abs_error != null ? Number(row.abs_error).toFixed(1) : "?";
      btn.innerHTML = `t=<strong>${row.relative_time_s}</strong>s · |e|=${ae}`;
      btn.title = `实际 ${row.vehicle_count_actual} → 预测 ${row.vehicle_count_pred}`;
      btn.addEventListener("click", async () => {
        input.value = String(row.relative_time_s);
        setGeomError("");
        await renderParkingGeometryPng(clip, input.value);
      });
      chips.appendChild(btn);
    }

    if (sugg.length) {
      input.value = String(sugg[0].relative_time_s);
    } else {
      input.value = "400";
    }
    await renderParkingGeometryPng(clip, input.value);
  } catch (e) {
    input.value = "400";
    await renderParkingGeometryPng(clip, input.value);
    setGeomError(String(e));
  }
}

function wireParkingGeometryControls() {
  const btn = document.getElementById("btnGeomRender");
  const input = document.getElementById("geomTimeInput");
  if (!btn || !input) return;
  btn.addEventListener("click", async () => {
    const clip = state.geomClip;
    if (!clip) return;
    setGeomError("");
    await renderParkingGeometryPng(clip, input.value);
  });
}

async function loadClipDashboard(clip) {
  if (!clip) {
    document.getElementById("clipDashboardSection").hidden = true;
    disposeClipTimelineChart();
    return;
  }
  try {
    const doc = await fetchClipSummary(clip);
    renderClipDashboard(doc);
  } catch (e) {
    renderClipDashboard({ ok: false, error: String(e), clip });
  }
}

function baseChartOption() {
  return {
    backgroundColor: "transparent",
    textStyle: { color: "#e8edf4", fontFamily: "Segoe UI, system-ui, sans-serif" },
    tooltip: {
      trigger: "axis",
      backgroundColor: "rgba(22, 29, 39, 0.95)",
      borderColor: "rgba(255,255,255,0.12)",
      textStyle: { color: "#e8edf4" },
    },
    grid: { left: 52, right: 18, top: 28, bottom: 44 },
    xAxis: {
      type: "category",
      boundaryGap: false,
      axisLine: { lineStyle: { color: "rgba(255,255,255,0.15)" } },
      axisLabel: { color: "#8b9cb3", rotate: 28, fontSize: 10 },
    },
    yAxis: {
      type: "value",
      name: "辆",
      nameTextStyle: { color: "#8b9cb3", fontSize: 11 },
      splitLine: { lineStyle: { color: "rgba(255,255,255,0.06)" } },
      axisLabel: { color: "#8b9cb3" },
    },
    series: [
      {
        name: "预测车辆数",
        type: "line",
        smooth: 0.25,
        showSymbol: false,
        lineStyle: { width: 2, color: "#3dd6c3" },
        areaStyle: {
          color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: "rgba(61, 214, 195, 0.35)" },
            { offset: 1, color: "rgba(61, 214, 195, 0.02)" },
          ]),
        },
        data: [],
      },
    ],
    animationDurationUpdate: 600,
    animationEasingUpdate: "cubicOut",
  };
}

/** Category axis needs `xAxis.data`; series `data` must be numeric y values only. */
function forecastSeriesFromPoints(points) {
  if (!Array.isArray(points) || points.length === 0) {
    return { categories: [], values: [] };
  }
  const categories = [];
  const values = [];
  for (const p of points) {
    const xRaw =
      p.wall_datetime != null && String(p.wall_datetime).trim() !== ""
        ? String(p.wall_datetime)
        : String(p.relative_time_end_s ?? p.step ?? "");
    const label = xRaw.length > 24 ? `${xRaw.slice(0, 21)}…` : xRaw || "—";
    const y = Number(p.vehicle_count_pred);
    categories.push(label);
    values.push(Number.isFinite(y) ? y : null);
  }
  return { categories, values };
}

function disposeForecastCharts() {
  if (state.chart7) {
    try {
      state.chart7.dispose();
    } catch (_) {
      /* ignore */
    }
    state.chart7 = null;
  }
  if (state.chart3m) {
    try {
      state.chart3m.dispose();
    } catch (_) {
      /* ignore */
    }
    state.chart3m = null;
  }
}

function resizeForecastChartsSoon() {
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      state.chart7?.resize();
      state.chart3m?.resize();
    });
  });
}

function setHint(el, text, isError) {
  if (!text) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.hidden = false;
  el.innerHTML = isError ? `<strong>提示</strong> ${text}` : text;
}

async function fetchSession() {
  const r = await fetch("/api/session");
  return r.json();
}

async function attachPredictionRunGui(runDir) {
  const errEl = document.getElementById("predModelErr");
  const hint = document.getElementById("forecastHint");
  if (errEl) {
    errEl.hidden = true;
    errEl.textContent = "";
  }
  if (hint) {
    setHint(hint, "正在附加预测并生成 7 天 / 3 个月运营曲线（LSTM 自回归）…", false);
  }
  try {
    const r = await fetch("/api/attach_prediction_run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_dir: runDir }),
    });
    const j = await r.json();
    if (!j.ok) {
      if (errEl) {
        errEl.textContent = j.error || "附加预测目录失败";
        errEl.hidden = false;
      }
      if (hint) setHint(hint, j.error || "附加预测失败", true);
      return false;
    }
    if (j.forecast_warning && hint) {
      setHint(hint, `测试集预测已就绪，但运营曲线未生成：${j.forecast_warning}`, true);
    }
    state.forecastDataLoaded = false;
    state.lastForecastPayload = null;
    return true;
  } catch (e) {
    if (errEl) {
      errEl.textContent = String(e);
      errEl.hidden = false;
    }
    return false;
  }
}

async function loadPredictionModelCard() {
  const status = document.getElementById("predModelStatus");
  const chips = document.getElementById("predRecentRuns");
  if (!status || !chips) return;
  try {
    const r = await fetch("/api/prediction_model_context", { cache: "no-store" });
    const d = await r.json();
    if (!d.ok) {
      status.textContent = "无法读取预测上下文。";
      chips.replaceChildren();
      return;
    }
    const meta = d.attached_predictions_meta;
    const lines = [
      `config.yaml → model.name：${d.config_yaml_model_name || "—"}`,
      `model_pt：${(d.model_pt_files || []).length ? (d.model_pt_files || []).join(", ") : "（暂无 .pt）"}`,
      d.prediction_run_dir ? `已附加目录：${d.prediction_run_dir}` : "尚未附加预测目录（可先点「默认」）",
      meta && meta.model_name
        ? `test_predictions 内模型标记：${meta.model_name} · window ${meta.window} · horizon ${meta.horizon}`
        : "此目录下尚无 test_predictions_llm.json（附加后会按需跑 predict）。",
    ];
    status.textContent = lines.join("\n");
    chips.replaceChildren();
    for (const row of d.recent_result_runs || []) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "btn pred-chip";
      const short = row.run_dir.startsWith("result/") ? row.run_dir.slice("result/".length) : row.run_dir;
      b.textContent = short;
      b.title = row.run_dir;
      b.addEventListener("click", async () => {
        if (await attachPredictionRunGui(row.run_dir)) {
          await refreshAll();
        }
      });
      chips.appendChild(b);
    }
  } catch (e) {
    status.textContent = String(e);
    chips.replaceChildren();
  }
}

function wirePredictionModelCard() {
  document.querySelectorAll("[data-pred-attach]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const rd = btn.getAttribute("data-pred-attach");
      if (rd == null) return;
      if (await attachPredictionRunGui(rd)) {
        await refreshAll();
      }
    });
  });
}

async function fetchForecast() {
  const r = await fetch("/api/forecast?section=both&max_points=400");
  return r.json();
}

function ensureCharts() {
  if (!window.echarts) return false;
  const el7 = document.getElementById("chart7");
  const el3 = document.getElementById("chart3m");
  if (!el7 || !el3) return false;
  if (state.chart7) {
    try {
      state.chart7.dispose();
    } catch (_) {
      /* ignore */
    }
    state.chart7 = null;
  }
  if (state.chart3m) {
    try {
      state.chart3m.dispose();
    } catch (_) {
      /* ignore */
    }
    state.chart3m = null;
  }
  state.chart7 = echarts.init(el7, null, { renderer: "canvas" });
  state.chart3m = echarts.init(el3, null, { renderer: "canvas" });
  return true;
}

function applyForecast(data) {
  const hint = document.getElementById("forecastHint");
  const meta7 = document.getElementById("meta7");
  const meta3m = document.getElementById("meta3m");
  if (data && data.ok) {
    state.lastForecastPayload = data;
    state.forecastDataLoaded = true;
  }

  if (!data || !data.ok) {
    setHint(hint, (data && data.error) || "运营预测请求失败", true);
    if (meta7) meta7.textContent = "—";
    if (meta3m) meta3m.textContent = "—";
    disposeForecastCharts();
    return;
  }

  const n7 = data.near_term_7d;
  const n3 = data.long_term_3m;
  const pts7 = (n7 && n7.points) || [];
  const pts3 = (n3 && n3.points) || [];
  const hasSeries = pts7.length > 0 || pts3.length > 0;

  if (data.forecast_ok === false || !hasSeries) {
    setHint(
      hint,
      (data.error || "无 7 天/3 个月运营预测数据") +
        "。请附加预测目录（默认或新建 run）；系统会按 LSTM 权重自动生成 parking_operation_forecast_llm.json（需 config horizon=1）。",
      true
    );
    if (meta7) meta7.textContent = "—";
    if (meta3m) meta3m.textContent = "—";
    disposeForecastCharts();
    return;
  }

  if (!window.echarts) {
    setHint(hint, "ECharts 未加载，无法绘制运营预测曲线。", true);
    return;
  }

  const modelTag =
    data.meta && data.meta.model_name ? ` · 模型 ${data.meta.model_name}` : "";
  setHint(hint, ((data.meta && data.meta.note) || "运营预测已加载") + modelTag, false);
  if (n7) {
    meta7.textContent = `stride ${n7.stride_seconds}s · ${n7.n_points_returned}/${n7.n_points_total} 点`;
  }
  if (n3) {
    meta3m.textContent = `stride ${n3.stride_seconds}s · ${n3.n_points_returned}/${n3.n_points_total} 点`;
  }

  if (!ensureCharts()) return;

  const s7 = forecastSeriesFromPoints(pts7);
  const opt7 = baseChartOption();
  opt7.xAxis.data = s7.categories;
  opt7.series[0].name = "vehicle_count 预测";
  opt7.series[0].data = s7.values;
  opt7.series[0].showSymbol = s7.values.length <= 96;
  state.chart7.setOption(opt7, true);

  const s3 = forecastSeriesFromPoints(pts3);
  const opt3 = baseChartOption();
  opt3.xAxis.data = s3.categories;
  opt3.series[0].name = "vehicle_count 预测";
  opt3.series[0].lineStyle.color = "#f0b429";
  opt3.series[0].areaStyle = {
    color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
      { offset: 0, color: "rgba(240, 180, 41, 0.28)" },
      { offset: 1, color: "rgba(240, 180, 41, 0.02)" },
    ]),
  };
  opt3.series[0].data = s3.values;
  opt3.series[0].showSymbol = s3.values.length <= 96;
  state.chart3m.setOption(opt3, true);
  resizeForecastChartsSoon();
}

async function fetchParkingLotSummary() {
  const r = await fetch("/api/parking_lot_summary", { cache: "no-store" });
  return r.json();
}

function disposeLotsCompareChart() {
  if (state.chartLotsCompare) {
    try {
      state.chartLotsCompare.dispose();
    } catch (_) {
      /* ignore */
    }
    state.chartLotsCompare = null;
  }
}

function fmtAnalyzeNum(x, digits = 2) {
  if (x == null || x === "" || Number.isNaN(Number(x))) return "—";
  return Number(x).toFixed(digits);
}

/**
 * Multi-lot CSV summary: KPI strip + horizontal bar chart (no wall of text).
 * @param {HTMLElement} root
 * @param {{ ok: boolean, error?: string, doc?: object, path?: string }} data
 * @param {string | null} selectedClip session clip to highlight on chart
 */
function renderParkingLotAnalyzeVisual(root, data, selectedClip) {
  if (!root) return;
  root.replaceChildren();
  disposeLotsCompareChart();

  if (!data.ok) {
    const p = document.createElement("p");
    p.className = "analyze-error-msg";
    p.textContent = data.error || "暂无摘要";
    root.appendChild(p);
    return;
  }

  const doc = data.doc || {};
  const path = data.path || "";
  const ov = doc.overall || {};
  const tg = ov.target || {};
  const targetCol = doc.target_col || "vehicle_count";

  const kpis = document.createElement("div");
  kpis.className = "analyze-kpis";
  function addKpi(label, value, muted) {
    const d = document.createElement("div");
    d.className = "analyze-kpi";
    const k = document.createElement("span");
    k.className = "k";
    k.textContent = label;
    const v = document.createElement("span");
    v.className = muted ? "v v-muted" : "v";
    v.textContent = value;
    d.appendChild(k);
    d.appendChild(v);
    kpis.appendChild(d);
  }
  addKpi("停车场数量", String(doc.n_lots ?? "—"), true);
  addKpi(`全库平均 · ${targetCol}`, fmtAnalyzeNum(tg.mean), false);
  addKpi("全库最小", fmtAnalyzeNum(tg.min), true);
  addKpi("全库最大", fmtAnalyzeNum(tg.max), true);
  root.appendChild(kpis);

  const dyn = ov.dynamic;
  const sta = ov.static;
  if (dyn || sta) {
    const chips = document.createElement("div");
    chips.className = "analyze-chips";
    if (dyn) {
      const s = document.createElement("span");
      s.className = "analyze-chip";
      s.innerHTML = `<strong>动态车</strong> μ=${fmtAnalyzeNum(dyn.mean)}`;
      chips.appendChild(s);
    }
    if (sta) {
      const s = document.createElement("span");
      s.className = "analyze-chip";
      s.innerHTML = `<strong>障碍车</strong> μ=${fmtAnalyzeNum(sta.mean)}`;
      chips.appendChild(s);
    }
    root.appendChild(chips);
  }

  const lots = doc.lots || {};
  const rows = Object.keys(lots)
    .map((k) => {
      const lo = lots[k];
      const m = Number((lo.target || {}).mean ?? 0);
      const n = lo.n_samples_5s ?? 0;
      return { key: k, mean: m, n };
    })
    .sort((a, b) => b.mean - a.mean);

  if (rows.length) {
    const pickWrap = document.createElement("div");
    pickWrap.className = "analyze-lot-picker-wrap";
    const pickTitle = document.createElement("p");
    pickTitle.className = "analyze-lot-picker-title";
    pickTitle.textContent = "选择当前停车场（与下方数据看板、运营建议联动）";
    const pickScroll = document.createElement("div");
    pickScroll.className = "analyze-lot-picker";
    pickScroll.setAttribute("role", "group");
    pickScroll.setAttribute("aria-label", "按名称选择停车场");
    for (const r of rows) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "analyze-lot-chip";
      if (selectedClip === r.key) b.classList.add("analyze-lot-chip--current");
      b.textContent = `${r.key} · μ${r.mean.toFixed(2)} · ${r.n} 点`;
      b.title = `将「${r.key}」设为当前停车场`;
      b.addEventListener("click", () => {
        void selectParkingLotFromGui(r.key);
      });
      pickScroll.appendChild(b);
    }
    pickWrap.appendChild(pickTitle);
    pickWrap.appendChild(pickScroll);
    root.appendChild(pickWrap);
  }

  const chartEl = document.createElement("div");
  chartEl.className = "chart-wrap chart-wrap-lots";
  chartEl.setAttribute("role", "img");
  chartEl.setAttribute("aria-label", "各停车场平均车辆数对比；点击条形可选场");
  root.appendChild(chartEl);

  if (!rows.length) {
    chartEl.style.minHeight = "72px";
    const p = document.createElement("p");
    p.className = "analyze-placeholder";
    p.style.margin = "0";
    p.textContent = "摘要中无各停车场条目。";
    chartEl.appendChild(p);
  } else if (!window.echarts) {
    chartEl.style.minHeight = "72px";
    const p = document.createElement("p");
    p.className = "analyze-placeholder";
    p.style.margin = "0";
    p.textContent = "ECharts 未加载，无法显示对比图。";
    chartEl.appendChild(p);
  } else {
    const h = Math.max(140, Math.min(520, 40 + rows.length * 24));
    chartEl.style.height = `${h}px`;
    state.chartLotsCompare = echarts.init(chartEl, null, { renderer: "canvas" });
    const names = rows.map((r) => r.key);
    const seriesData = rows.map((r) => ({
      value: r.mean,
      itemStyle: {
        color: selectedClip === r.key ? "#3dd6c3" : "rgba(90, 109, 130, 0.92)",
        borderRadius: [0, 5, 5, 0],
      },
    }));
    state.chartLotsCompare.setOption(
      {
        backgroundColor: "transparent",
        textStyle: { color: "#e8edf4", fontFamily: "Segoe UI, system-ui, sans-serif" },
        tooltip: {
          trigger: "axis",
          axisPointer: { type: "shadow" },
          backgroundColor: "rgba(22, 29, 39, 0.95)",
          borderColor: "rgba(255,255,255,0.12)",
          formatter(ps) {
            if (!ps || !ps.length) return "";
            const i = ps[0].dataIndex;
            const r = rows[i];
            return `${r.key}<br/>平均 ${targetCol}: <b>${r.mean.toFixed(2)}</b><br/>5s 样本: ${r.n}<br/><span style="opacity:0.85">点击条形设为当前停车场</span>`;
          },
        },
        grid: { left: 6, right: rows.length <= 20 ? 52 : 36, top: 8, bottom: 8, containLabel: true },
        xAxis: {
          type: "value",
          name: "均值",
          nameTextStyle: { color: "#8b9cb3", fontSize: 10 },
          axisLabel: { color: "#8b9cb3", fontSize: 10 },
          splitLine: { lineStyle: { color: "rgba(255,255,255,0.06)" } },
        },
        yAxis: {
          type: "category",
          data: names,
          inverse: true,
          axisLine: { show: false },
          axisTick: { show: false },
          axisLabel: {
            color: "#a8bdd4",
            fontSize: 10,
            width: 220,
            overflow: "break",
            lineHeight: 14,
          },
        },
        series: [
          {
            type: "bar",
            barMaxWidth: 22,
            data: seriesData,
            cursor: "pointer",
            label: {
              show: rows.length <= 28,
              position: "right",
              color: "#8b9cb3",
              fontSize: 9,
              formatter: (p) => {
                const v = typeof p.value === "object" && p.value != null ? p.value.value : p.value;
                return Number(v).toFixed(1);
              },
            },
          },
        ],
      },
      true
    );
    state.chartLotsCompare.off("click");
    state.chartLotsCompare.on("click", (ev) => {
      const name = ev && (ev.name || (typeof ev.dataIndex === "number" ? names[ev.dataIndex] : ""));
      if (name) void selectParkingLotFromGui(String(name));
    });
    requestAnimationFrame(() => {
      requestAnimationFrame(() => state.chartLotsCompare?.resize());
    });
  }

  if (selectedClip && rows.some((r) => r.key === selectedClip)) {
    const note = document.createElement("p");
    note.className = "analyze-placeholder";
    note.style.margin = "0.5rem 0 0";
    note.textContent = `当前已选：${selectedClip}（条形与列表已高亮；可点击其他场切换）`;
    root.appendChild(note);
  }

  const det = document.createElement("details");
  det.className = "analyze-details";
  const sum = document.createElement("summary");
  sum.textContent = "文件路径与字段说明";
  const inner = document.createElement("div");
  inner.className = "analyze-details-inner";
  inner.innerHTML = `摘要文件 <code>${escapeHtml(path)}</code><br/>dataset_root <code>${escapeHtml(
    String(doc.dataset_root || "—")
  )}</code> · target_col <code>${escapeHtml(String(targetCol))}</code>`;
  det.appendChild(sum);
  det.appendChild(inner);
  root.appendChild(det);
}

async function loadParkingLotSummaryIntoUi(selectedClip) {
  const root = document.getElementById("analyzeVisualRoot");
  if (!root) return;
  try {
    const data = await fetchParkingLotSummary();
    renderParkingLotAnalyzeVisual(root, data, selectedClip ?? null);
  } catch (e) {
    renderParkingLotAnalyzeVisual(root, { ok: false, error: "读取失败: " + String(e) }, null);
  }
}

async function runParkingLotAnalysisFromGui() {
  const root = document.getElementById("analyzeVisualRoot");
  if (!root) return;
  root.replaceChildren();
  disposeLotsCompareChart();
  const loading = document.createElement("p");
  loading.className = "analyze-placeholder";
  loading.textContent = "正在运行 analyze_parking_lots…";
  root.appendChild(loading);
  try {
    const r = await fetch("/api/run_parking_lot_analysis", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    const j = await r.json();
    if (!j.ok) {
      renderParkingLotAnalyzeVisual(root, { ok: false, error: j.error || "运行失败" }, null);
    } else {
      const data = await fetchParkingLotSummary();
      let clip = null;
      try {
        const sess = await fetchSession();
        clip = sess.ok && sess.session && sess.session.selected_clip ? sess.session.selected_clip : null;
      } catch (_) {
        clip = null;
      }
      renderParkingLotAnalyzeVisual(root, data, clip);
    }
  } catch (e) {
    renderParkingLotAnalyzeVisual(root, { ok: false, error: String(e) }, null);
  } finally {
    await refreshAll();
  }
}

const REFRESH_DEBOUNCE_MS = 450;
const REFRESH_PERIODIC_MS = 4 * 60 * 1000;

/** 切回前台 / 窗口聚焦时合并为一次刷新，减轻连点与切标签抖动 */
function scheduleDebouncedRefreshAll() {
  if (Date.now() < state.refreshGuardUntil) return;
  if (state.refreshDebounceTimer != null) {
    clearTimeout(state.refreshDebounceTimer);
  }
  state.refreshDebounceTimer = setTimeout(() => {
    state.refreshDebounceTimer = null;
    void refreshAll();
  }, REFRESH_DEBOUNCE_MS);
}

async function refreshAll() {
  let selectedClip = null;
  try {
    const sess = await fetchSession();
    if (sess.ok && sess.session) {
      selectedClip = sess.session.selected_clip || null;
      try {
        await applySessionToGui(sess.session);
      } catch (err) {
        console.error("[gui] applySessionToGui:", err);
      }
    } else {
      document.getElementById("sessionPill").textContent = JSON.stringify(sess);
      document.getElementById("clipDashboardSection").hidden = true;
    }
  } catch (e) {
    document.getElementById("sessionPill").textContent = "会话加载失败";
    document.getElementById("clipDashboardSection").hidden = true;
  }

  updateClipAccPlaceholder(selectedClip);

  await loadParkingLotSummaryIntoUi(selectedClip);
  await loadRevenuePanel(selectedClip);
  await refreshManagementToolSuggestions();
  await refreshAgentSuggestionsCard();
  await loadPredictionModelCard();
  void ensureForecastChartsLoaded();
}

/** 结束对话：清空 history / 消息；可选清空管理建议时间线 */
function resetChatConversation(clearMgmt = false) {
  state.chatEpoch += 1;
  state.history = [];
  state.nextChatTurn = 0;
  const box = document.getElementById("messages");
  if (box) box.replaceChildren();
  const typing = document.getElementById("typing");
  if (typing) {
    typing.classList.remove("active");
    typing.textContent = "";
  }
  const ta = document.getElementById("input");
  if (ta) ta.value = "";
  if (clearMgmt) {
    void clearMgmtHistory();
  }
}

function scrollMessagesToEnd() {
  const box = document.getElementById("messages");
  if (!box) return;
  box.scrollTop = box.scrollHeight;
}

function appendMessage(role, text, isError, chatTurnId = null) {
  const box = document.getElementById("messages");
  if (!box) {
    console.warn("[gui] #messages container missing");
    return;
  }
  if (isError) {
    const div = document.createElement("div");
    div.className = "msg msg-err";
    if (chatTurnId != null) div.dataset.chatTurn = String(chatTurnId);
    div.textContent = text;
    box.appendChild(div);
    scrollMessagesToEnd();
    return;
  }
  if (role === "user") {
    const div = document.createElement("div");
    div.className = "msg msg-user";
    if (chatTurnId != null) div.dataset.chatTurn = String(chatTurnId);
    div.textContent = text;
    box.appendChild(div);
    scrollMessagesToEnd();
    return;
  }
  const inMgmt =
    chatTurnId != null && state.mgmtHistory.some((entry) => entry.chatTurnId === chatTurnId);
  if (!isLongReply(text)) {
    const div = document.createElement("div");
    div.className = "msg msg-agent msg-md-bubble";
    if (chatTurnId != null) div.dataset.chatTurn = String(chatTurnId);
    div.innerHTML = renderMarkdownSafe(text);
    if (inMgmt) {
      const badge = document.createElement("span");
      badge.className = "msg-mgmt-badge";
      badge.textContent = "已收录至管理建议";
      div.appendChild(badge);
    }
    box.appendChild(div);
    scrollMessagesToEnd();
    return;
  }
  const wrap = document.createElement("div");
  wrap.className = "msg msg-agent msg-agent-collapsible";
  if (chatTurnId != null) wrap.dataset.chatTurn = String(chatTurnId);
  const det = document.createElement("details");
  det.open = false;
  const sum = document.createElement("summary");
  const lines = text.split("\n").length;
  sum.textContent = `长回复（约 ${text.length} 字 / ${lines} 行）· 点击展开；展开后框内可上下滚动`;
  const inner = document.createElement("div");
  inner.className = "msg-body-scroll msg-md-safe";
  inner.innerHTML = renderMarkdownSafe(text);
  det.appendChild(sum);
  det.appendChild(inner);
  wrap.appendChild(det);
  box.appendChild(wrap);
  scrollMessagesToEnd();
}

async function sendChat(text, chatTurnId) {
  const typing = document.getElementById("typing");
  const epochAtSend = state.chatEpoch;
  if (typing) {
    typing.classList.add("active");
    typing.textContent = "Agent 正在思考…";
  }
  let selectedClip = null;
  try {
    const sess = await fetchSession();
    if (sess.ok && sess.session) selectedClip = sess.session.selected_clip || null;
  } catch (_) {
    selectedClip = null;
  }
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, history: state.history }),
    });
    const data = await r.json();
    if (typing) {
      typing.classList.remove("active");
      typing.textContent = "";
    }
    if (epochAtSend !== state.chatEpoch) {
      return;
    }
    if (!data.ok) {
      appendMessage("agent", data.error || "错误", true, chatTurnId);
      return;
    }
    const reply = data.reply || "";
    const mgmt = extractManagementSuggestionsForCard(text, reply);
    if (mgmt.chunk) {
      await pushMgmtHistoryEntry({
        chatTurnId,
        userText: text,
        excerptMd: mgmt.chunk,
        clip: selectedClip,
      });
    }
    appendMessage("agent", reply, false, chatTurnId);
    state.history.push({ role: "user", content: text });
    state.history.push({ role: "assistant", content: reply });
    void refreshDashboardAfterChat();
  } catch (e) {
    if (typing) {
      typing.classList.remove("active");
      typing.textContent = "";
    }
    if (epochAtSend !== state.chatEpoch) {
      return;
    }
    appendMessage("agent", String(e), true, chatTurnId);
  }
}

async function refreshDashboardAfterChat() {
  let selectedClip = null;
  try {
    const sess = await fetchSession();
    if (sess.ok && sess.session) selectedClip = sess.session.selected_clip || null;
  } catch (_) {
    selectedClip = null;
  }
  await refreshManagementToolSuggestions();
  await refreshAgentSuggestionsCard();
  await loadRevenuePanel(selectedClip);
}


function isChatSendEnterKey(e) {
  return e.key === "Enter" || e.key === "NumpadEnter";
}

/** 仅 Ctrl/⌘+Enter 发送；直接回车保留为换行输入 */
function shouldSubmitChatFromKeydown(e) {
  if (!isChatSendEnterKey(e)) return false;
  if (e.isComposing || e.keyCode === 229) return false;
  return e.ctrlKey || e.metaKey;
}

async function submitChatFromForm() {
  const ta = document.getElementById("input");
  if (!ta || state.chatSending) return;
  const t = ta.value.trim();
  if (!t) return;
  state.chatSending = true;
  try {
    ta.value = "";
    const turnId = state.nextChatTurn++;
    appendMessage("user", t, false, turnId);
    await sendChat(t, turnId);
  } finally {
    state.chatSending = false;
  }
}

/** 必须在任何 await refreshAll 之前同步绑定，避免未注册时表单默认提交导致整页刷新、消息丢失 */
function wireChatPanel() {
  if (state.chatWired) return;
  const form = document.getElementById("chatForm");
  const ta = document.getElementById("input");
  if (!form || !ta) {
    console.warn("[gui] chat panel elements missing (chatForm / input)");
    return;
  }
  state.chatWired = true;

  form.setAttribute("action", "javascript:void(0)");
  form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    void submitChatFromForm();
  });

  ta.addEventListener("keydown", (e) => {
    if (!shouldSubmitChatFromKeydown(e)) return;
    e.preventDefault();
    void submitChatFromForm();
  });

  const isMac =
    typeof navigator !== "undefined" &&
    /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent || "");
  const sendKbdHint = document.getElementById("chatSendKbd");
  if (sendKbdHint) sendKbdHint.textContent = isMac ? "⌘+Enter 发送" : "Ctrl+Enter 发送";
  const promptHint = document.getElementById("chatSendPromptHint");
  if (promptHint) promptHint.textContent = "回车换行";
  const sendBtn = document.getElementById("btnSendChat");
  if (sendBtn) {
    sendBtn.title = isMac ? "⌘+Enter 发送 · 回车换行" : "Ctrl+Enter 发送 · 回车换行";
  }

  const CHAT_PROMPT_EXAMPLE = "分析当前路段占用率与收入，并给出管理建议";
  const sendTemplate = document.getElementById("chatSendTemplate");
  if (sendTemplate) {
    sendTemplate.title = "点击填入示例提示词";
    sendTemplate.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      const cur = ta.value.trim();
      ta.value = cur ? `${ta.value.replace(/\s*$/, "")}\n${CHAT_PROMPT_EXAMPLE}` : CHAT_PROMPT_EXAMPLE;
      ta.focus();
      const end = ta.value.length;
      ta.setSelectionRange(end, end);
    });
  }

}

function showShutdownGoodbye(message) {
  const msg = escapeHtml(message || "服务已结束。");
  const screen = document.createElement("div");
  screen.className = "app-shutdown-screen";
  const card = document.createElement("div");
  card.className = "app-shutdown-card";
  const h1 = document.createElement("h1");
  h1.textContent = "已结束";
  const p1 = document.createElement("p");
  p1.innerHTML = msg;
  const p2 = document.createElement("p");
  p2.className = "app-shutdown-note";
  p2.textContent =
    "若标签页未自动关闭，请手动关闭此页；终端中的 run_agent.py 进程将退出。";
  card.appendChild(h1);
  card.appendChild(p1);
  card.appendChild(p2);
  screen.appendChild(card);
  document.body.replaceChildren(screen);
}

async function shutdownApplication() {
  const confirmed = window.confirm(
    "确定要结束程序吗？\n\n将关闭本地 Agent 后端服务，并尝试关闭当前看板页面。预测目录与 temp 中的历史文件不会自动删除。"
  );
  if (!confirmed) return;

  const btn = document.getElementById("btnShutdownApp");
  if (btn) btn.disabled = true;

  let message = "服务已结束，页面即将关闭。";
  try {
    const r = await fetch("/api/shutdown", { method: "POST", cache: "no-store" });
    const d = await r.json().catch(() => ({}));
    if (d && d.message) message = String(d.message);
  } catch (_) {
    message = "本地服务已停止或无法连接。请手动关闭此标签页。";
  }

  showShutdownGoodbye(message);
  window.setTimeout(() => {
    try {
      window.close();
    } catch (_) {
      /* ignore */
    }
  }, 600);
}

async function init() {
  wireChatPanel();
  wirePricingControls();
  wirePredictionModelCard();
  wireParkingGeometryControls();

  const btnRun = document.getElementById("btnRunAnalyze");
  if (btnRun) btnRun.addEventListener("click", () => runParkingLotAnalysisFromGui());

  wireDashboardAccordions();
  wireEndChatDialog();
  wireGeomLightbox();

  await loadMgmtHistoryFromServer();

  void refreshAll().catch((err) => {
    console.error("[gui] refreshAll failed:", err);
  });
  state.refreshGuardUntil = Date.now() + 2000;

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
      scheduleDebouncedRefreshAll();
    }
  });
  window.addEventListener("focus", () => {
    scheduleDebouncedRefreshAll();
  });
  window.setInterval(() => {
    if (document.visibilityState === "visible" && Date.now() >= state.refreshGuardUntil) {
      void refreshAll();
    }
  }, REFRESH_PERIODIC_MS);

  document.getElementById("btnRefresh").addEventListener("click", () => refreshAll());

  const btnShutdown = document.getElementById("btnShutdownApp");
  if (btnShutdown) btnShutdown.addEventListener("click", () => void shutdownApplication());

  window.addEventListener("resize", () => {
    state.chart7?.resize();
    state.chart3m?.resize();
    state.chartClipTimeline?.resize();
    state.chartLotsCompare?.resize();
    state.chartRevenue?.resize();
  });
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", () => void init());
} else {
  void init();
}
