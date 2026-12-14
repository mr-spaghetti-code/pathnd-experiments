"use strict";
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const IMG_MIME = new Set(["image/jpeg", "image/png", "image/webp", "image/gif"]);

// ---------- Explorer iframe (another local origin) ----------
const qsExplorer = new URLSearchParams(location.search).get("explorer");
const EXPLORER = qsExplorer && /^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/.test(qsExplorer) ? qsExplorer : "http://127.0.0.1:8790";
const frame = $("#explorer");
frame.src = EXPLORER + "/#/cohort";
$("#openExplorer").href = EXPLORER;
let viewing = null;          // slide currently open in the Explorer (reported by the iframe)
window.addEventListener("message", e => {
  if (e.origin !== EXPLORER || !e.data || e.data.type !== "explorer-route") return;
  viewing = /^S[0-9a-f]{6}$/.test(e.data.bid || "") ? e.data.bid : null;
  $("#viewing").textContent = viewing ? `viewing ${viewing}` : "no slide open";
});

let noteTimer = null;
function showView(ev) {
  if (!ev || ev.type !== "view" || !/^S[0-9a-f]{6}$/.test(ev.bid || "")) return;
  frame.contentWindow.postMessage({type: "view", bid: ev.bid, box: ev.box || null, overlay: ev.overlay || "none"}, EXPLORER);
  const n = $("#vnote");
  const ov = ev.overlay && ev.overlay !== "none" ? ` · ${ev.overlay}` : "";
  n.textContent = `${ev.bid}${ov}${ev.note ? " · " + ev.note : ""}`; n.hidden = false;
  clearTimeout(noteTimer); noteTimer = setTimeout(() => { n.hidden = true; }, 9000);
}
let frameLoaded = false, queued = null;
frame.addEventListener("load", () => { frameLoaded = true; if (queued) { const q = queued; queued = null; setTimeout(() => showView(q), 200); } });
const vev = new EventSource("/api/viewer-events");
vev.addEventListener("view", e => { const ev = JSON.parse(e.data); if (frameLoaded) showView(ev); else queued = ev; });

// ---------- tiny markdown (input is escaped first) ----------
function inl(s) {
  return esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/(^|[\s(])\*([^*\s][^*]*)\*/g, "$1<i>$2</i>").replace(/(^|[\s(])_([^_\s][^_]*)_/g, "$1<i>$2</i>");
}
function md(t) {
  const L = t.split("\n"), out = []; let i = 0;
  while (i < L.length) {
    const l = L[i];
    if (l.trim().startsWith("```")) { const c = []; i++; while (i < L.length && !L[i].trim().startsWith("```")) c.push(esc(L[i++])); i++; out.push(`<pre>${c.join("\n")}</pre>`); }
    else if (/^#{1,4} /.test(l)) { const n = l.match(/^#+/)[0].length; out.push(`<h${n + 1}>${inl(l.slice(n + 1))}</h${n + 1}>`); i++; }
    else if (l.trim().startsWith("|")) {
      const rows = []; while (i < L.length && L[i].trim().startsWith("|")) { const r = L[i].trim(); if (!/^\|[\s:|-]+\|?$/.test(r)) rows.push(r); i++; }
      out.push("<table>" + rows.map((r, j) => "<tr>" + r.replace(/^\||\|$/g, "").split("|").map(c => j ? `<td>${inl(c.trim())}</td>` : `<th>${inl(c.trim())}</th>`).join("") + "</tr>").join("") + "</table>");
    }
    else if (/^\s*[-*] /.test(l)) { const it = []; while (i < L.length && /^\s*[-*] /.test(L[i])) it.push(`<li>${inl(L[i++].replace(/^\s*[-*] /, ""))}</li>`); out.push(`<ul>${it.join("")}</ul>`); }
    else if (/^\s*\d+[.)] /.test(l)) { const it = []; while (i < L.length && /^\s*\d+[.)] /.test(L[i])) it.push(`<li>${inl(L[i++].replace(/^\s*\d+[.)] /, ""))}</li>`); out.push(`<ol>${it.join("")}</ol>`); }
    else if (l.trim()) { const p = []; while (i < L.length && L[i].trim() && !/^(#{1,4} |\s*[-*] |\s*\d+[.)] |\s*\||\s*```)/.test(L[i])) p.push(inl(L[i++])); out.push(`<p>${p.join("<br>")}</p>`); }
    else i++;
  }
  return out.join("");
}

// ---------- chat ----------
let sid = sessionStorage.getItem("copilot_sid");
if (!sid) { sid = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now()).replace(/[^A-Za-z0-9_-]/g, ""); sessionStorage.setItem("copilot_sid", sid); }
let busy = false, totalTurns = 0;
const log = $("#log");
const scroll = () => { log.scrollTop = log.scrollHeight; };

const EXAMPLES = [
  "Which DLPFC slides have the highest AT8 burden? Show me the top one.",
  "Look at the hotspot of amyloid on S016b8b and describe what you see.",
  "Is tau mostly in grey or white matter on this slide?",
  "Find tissue similar to the centre of S001348 from other donors.",
  "Which slides have QC problems I should re-scan first?",
];
$("#examples").innerHTML = EXAMPLES.map(e => `<button class="ex" type="button">${esc(e)}</button>`).join("");
document.querySelectorAll(".ex").forEach(b => b.onclick = () => { if (!busy) { $("#q").value = b.textContent; send(); } });

function lightbox(src) { const lb = $("#lightbox"); lb.querySelector("img").src = src; lb.hidden = false; }
$("#lightbox").onclick = () => { $("#lightbox").hidden = true; };
document.addEventListener("keydown", e => { if (e.key === "Escape") $("#lightbox").hidden = true; });

function botTurn() {
  const el = document.createElement("div"); el.className = "msg bot"; log.appendChild(el);
  let seg = null, segText = "", raf = 0; const tools = [];
  const flush = () => { raf = 0; if (seg) seg.innerHTML = md(segText); scroll(); };
  return {
    text(t) {
      if (!seg) { seg = document.createElement("div"); seg.className = "seg md cursor"; el.appendChild(seg); segText = ""; }
      segText += t; if (!raf) raf = requestAnimationFrame(flush);
    },
    closeText() { if (seg) { flush(); seg.classList.remove("cursor"); } seg = null; },
    toolUse(name, input) {
      this.closeText();
      const d = document.createElement("details"); d.className = "tool";
      const s = document.createElement("summary");
      s.innerHTML = `<span class="spin"></span><span class="nm"></span><span class="st">running…</span>`;
      s.querySelector(".nm").textContent = name;
      const pre = document.createElement("pre"); pre.textContent = JSON.stringify(input ?? {}, null, 1);
      d.append(s, pre); el.appendChild(d);
      const imgs = document.createElement("div"); imgs.className = "imgs"; el.appendChild(imgs);
      tools.push({name, d, imgs, done: false}); scroll();
    },
    toolResult(name, isErr, n) {
      const t = tools.find(t => t.name === name && !t.done) || tools.filter(t => t.name === name).pop(); if (!t) return;
      t.done = true; t.d.classList.add(isErr ? "err" : "okd"); t.d.querySelector(".spin")?.remove();
      t.d.querySelector(".st").textContent = isErr ? "error" : (n ? `done · ${n} image${n > 1 ? "s" : ""}` : "done");
    },
    image(name, data, mime) {
      if (!IMG_MIME.has(mime)) return;
      const t = [...tools].reverse().find(t => t.name === name) || tools[tools.length - 1];
      const img = new Image(); img.src = `data:${mime};base64,${data}`; img.alt = name; img.onclick = () => lightbox(img.src);
      (t ? t.imgs : el).appendChild(img); scroll();
    },
    error(m) { this.closeText(); const d = document.createElement("div"); d.className = "errline"; d.textContent = m; el.appendChild(d); scroll(); },
    stop() { this.closeText(); tools.filter(t => !t.done).forEach(t => { t.done = true; t.d.querySelector(".spin")?.remove(); t.d.querySelector(".st").textContent = "no result"; }); },
    foot(ev) {
      this.stop();
      if (ev.is_error) this.error(`The agent stopped with an error (${ev.subtype || "error"}). Check the server log, the API key and the budget.`);
      const f = document.createElement("div"); f.className = "turnfoot";
      const c = ev.cost_usd != null ? `$${Number(ev.cost_usd).toFixed(3)}` : "cost n/a";
      const extra = ev.subtype && ev.subtype !== "success" ? ` · ${ev.subtype}` : "";
      f.textContent = `${ev.turns ?? "?"} turns · ${c}${extra}${ev.permission_denials ? ` · ${ev.permission_denials} denied tool calls` : ""}`;
      el.appendChild(f); scroll();
    },
  };
}

async function send() {
  const text = $("#q").value.trim(); if (!text || busy) return;
  busy = true; $("#send").disabled = true; $("#q").value = ""; $("#intro")?.remove();
  const u = document.createElement("div"); u.className = "msg user"; u.innerHTML = `<div class="bubble"></div>`;
  u.firstChild.textContent = text; log.appendChild(u); scroll();
  const turn = botTurn(); let gotDone = false;
  try {
    const r = await fetch("/api/ask", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({session_id: sid, text, viewing})});
    if (!r.ok || !r.body) { let m = `HTTP ${r.status}`; try { m = (await r.json()).error || m; } catch (e) {} turn.error(m); return; }
    const rd = r.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const {value, done} = await rd.read(); if (done) break;
      buf += dec.decode(value, {stream: true}).replace(/\r\n?/g, "\n");
      let k;
      while ((k = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, k); buf = buf.slice(k + 2);
        const data = block.split("\n").filter(l => l.startsWith("data:")).map(l => l.slice(5).replace(/^ /, "")).join("\n");
        if (!data) continue;
        let ev; try { ev = JSON.parse(data); } catch (e) { continue; }
        if (ev.type === "text_delta") turn.text(ev.text);
        else if (ev.type === "tool_use") turn.toolUse(ev.name, ev.input);
        else if (ev.type === "tool_result") turn.toolResult(ev.name, ev.is_error, ev.n_images);
        else if (ev.type === "image") turn.image(ev.name, ev.data, ev.mimeType);
        else if (ev.type === "error") turn.error(ev.message);
        else if (ev.type === "done") {
          gotDone = true; turn.foot(ev);
          totalTurns += ev.turns || 0;
          $("#foot").textContent = `conversation: ${totalTurns} turns · last reported cost $${Number(ev.cost_usd ?? 0).toFixed(3)}`;
        }
      }
    }
  } catch (e) { turn.error(`connection error: ${e.message}`); }
  finally { if (!gotDone) turn.stop(); busy = false; $("#send").disabled = false; $("#q").focus(); }
}

$("#form").onsubmit = e => { e.preventDefault(); send(); };
$("#q").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
$("#reset").onclick = async () => {
  if (busy) return;
  try { await fetch("/api/reset", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({session_id: sid})}); } catch (e) {}
  sid = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now()).replace(/[^A-Za-z0-9_-]/g, "");
  sessionStorage.setItem("copilot_sid", sid); totalTurns = 0; $("#foot").textContent = "";
  log.innerHTML = ""; const p = document.createElement("div"); p.className = "small"; p.textContent = "New conversation."; log.appendChild(p);
};
