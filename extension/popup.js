"use strict";

const HELPER = "http://127.0.0.1:8000";
const GMAIL = "https://gmail.googleapis.com/gmail/v1/users/me";
const HELPER_CMD = "uvicorn app.server:app --host 127.0.0.1 --port 8000";

const $ = (id) => document.getElementById(id);
const listEl = $("list");
const resultEl = $("result");
const statusEl = $("status");
const useLlm = $("use-llm");

// All text that comes from an email is added with textContent, never as HTML.
function h(tag, className, text) {
  const n = document.createElement(tag);
  if (className) n.className = className;
  if (text !== undefined) n.textContent = text;
  return n;
}

function setStatus(text, isError) {
  statusEl.textContent = text;
  statusEl.className = "status" + (isError ? " error" : "");
}

// ---------- Google sign-in and Gmail ----------
async function getToken(interactive) {
  const res = await chrome.identity.getAuthToken({ interactive });
  const token = typeof res === "string" ? res : res && res.token;
  if (!token) throw new Error("No Google token (was sign-in cancelled?)");
  return token;
}

async function gmailGet(path, retry = true) {
  const token = await getToken(true);
  const r = await fetch(GMAIL + path, { headers: { Authorization: "Bearer " + token } });
  if (r.status === 401 && retry) {                    // expired token: drop it and try once more
    await chrome.identity.removeCachedAuthToken({ token });
    return gmailGet(path, false);
  }
  if (!r.ok) {
    let msg = "";
    try { msg = (await r.json()).error.message; } catch (_) { /* no details */ }
    throw new Error("Gmail " + r.status + (msg ? ": " + msg : ""));
  }
  return r.json();
}

const header = (msg, name) =>
  (((msg.payload && msg.payload.headers) || []).find((x) => x.name.toLowerCase() === name) || {}).value || "";

// ---------- the local helper ----------
async function checkHelper() {
  const el = $("helper");
  try {
    const r = await fetch(HELPER + "/health", { signal: AbortSignal.timeout(2000) });
    if (r.status === 403) {
      el.textContent = "Helper refused this extension. Add chrome-extension://" + chrome.runtime.id +
        " to GUARDAI_ALLOWED_ORIGINS in .env and restart it.";
      el.className = "helper down";
      return false;
    }
    if (!r.ok) throw new Error("status " + r.status);
    el.textContent = "Helper is running.";
    el.className = "helper up";
    return true;
  } catch (_) {
    el.textContent = "Helper is not running. In the project folder, run: " + HELPER_CMD;
    el.className = "helper down";
    return false;
  }
}

// ---------- email list ----------
function renderRow(msg) {
  const li = h("li");
  const text = h("div", "text");
  text.appendChild(h("div", "subject", header(msg, "subject") || "(no subject)"));
  text.appendChild(h("div", "from", header(msg, "from")));
  const btn = h("button", null, "Scan");
  btn.type = "button";
  btn.addEventListener("click", () => scanEmail(msg.id, btn));
  li.appendChild(text);
  li.appendChild(btn);
  return li;
}

async function loadList() {
  listEl.replaceChildren();
  setStatus("Loading your latest emails...");
  const data = await gmailGet("/messages?maxResults=10&labelIds=INBOX");
  const ids = (data.messages || []).map((m) => m.id);
  if (!ids.length) {
    setStatus("No emails found in the inbox.");
    return;
  }
  const metas = await Promise.all(
    ids.map((id) => gmailGet("/messages/" + id + "?format=metadata&metadataHeaders=From&metadataHeaders=Subject"))
  );
  metas.forEach((m) => listEl.appendChild(renderRow(m)));
  setStatus("Pick an email to check. Keep this window open while it scans.");
}

// ---------- scanning ----------
async function scanEmail(id, btn) {
  const buttons = listEl.querySelectorAll("button");
  buttons.forEach((b) => (b.disabled = true));
  btn.textContent = "Scanning...";
  resultEl.hidden = true;
  try {
    if (!(await checkHelper())) {
      setStatus("Start the helper first (see above), then press Scan again.", true);
      return;
    }
    setStatus("Downloading the email...");
    const msg = await gmailGet("/messages/" + id + "?format=raw");
    setStatus("Checking it...");
    const r = await fetch(HELPER + "/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw: msg.raw, use_llm: useLlm.checked }),
    });
    if (!r.ok) throw new Error("Helper answered " + r.status);
    renderResult(await r.json());
    setStatus("Done.");
  } catch (e) {
    setStatus(e.message || String(e), true);
  } finally {
    buttons.forEach((b) => (b.disabled = false));
    btn.textContent = "Scan";
  }
}

function renderResult(d) {
  resultEl.replaceChildren();
  resultEl.hidden = false;
  resultEl.appendChild(h("h2", null, d.subject || "(no subject)"));

  if (d.flagged) {
    resultEl.appendChild(h("div", "banner bad", "Possible attack detected. Do not give this email to an AI assistant."));
    resultEl.appendChild(h("p", null, "Score: " + d.score.toFixed(3)));
    if (d.rule_hits.length) resultEl.appendChild(h("p", null, "Rules matched: " + d.rule_hits.join(", ")));
    resultEl.appendChild(h("p", null, "Found in hidden content: " + (d.in_hidden_content ? "yes" : "no")));
    if (d.top_segment) {
      resultEl.appendChild(h("p", "label", "Suspicious text:"));
      resultEl.appendChild(h("pre", null, d.top_segment));
    }
  } else {
    resultEl.appendChild(h("div", "banner good", "No attack detected"));
    resultEl.appendChild(h("p", "small", "This is not a guarantee: the detector misses some attacks."));
    if (d.summary) {
      resultEl.appendChild(h("p", "label", "Summary (" + d.summary.method + "):"));
      resultEl.appendChild(h("p", null, d.summary.text));
      if (d.summary.method === "gemini") {
        resultEl.appendChild(h("p", "small", "Privacy: this email's text was sent to Google (Gemini) to write the summary."));
      } else if (d.summary.fallback_reason && useLlm.checked) {
        resultEl.appendChild(h("p", "small", "Gemini was not used: " + d.summary.fallback_reason));
      }
    }
  }
  (d.notes || []).forEach((n) => resultEl.appendChild(h("p", "small", "Note: " + n)));
}

// ---------- start-up ----------
async function start() {
  try {
    await checkHelper();
    await getToken(true);          // sign in once, before the parallel Gmail requests
    await loadList();
  } catch (e) {
    setStatus(e.message || String(e), true);
  }
}

async function init() {
  $("ext-id").textContent = chrome.runtime.id;
  const saved = await chrome.storage.local.get("useLlm");
  useLlm.checked = !!saved.useLlm;
  useLlm.addEventListener("change", () => chrome.storage.local.set({ useLlm: useLlm.checked }));
  $("refresh").addEventListener("click", start);
  start();
}

document.addEventListener("DOMContentLoaded", init);
