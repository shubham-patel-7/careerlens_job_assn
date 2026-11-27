// Plain JS, no build. Everything from the server is job-post text from the open web: it is only ever put on the
// page with textContent (never innerHTML), and links are only made for http(s) URLs.
const log = document.querySelector("#log");
const form = document.querySelector("#form");
const input = document.querySelector("#input");
const send = document.querySelector("#send");
let sessionId = null;
try { sessionId = localStorage.getItem("careerlens_session"); } catch (e) { /* storage blocked: session lasts until reload */ }

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

function safeUrl(u) {
  try {
    const x = new URL(u);
    return x.protocol === "https:" || x.protocol === "http:" ? x.href : null;
  } catch (e) { return null; }
}

function link(href, label) {
  const url = safeUrl(href);
  if (!url) return null;
  const a = el("a", null, label);
  a.href = url;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  return a;
}

function jobCard(j) {
  const card = el("div", "job");
  card.append(el("h2", null, `${j.title} — ${j.company}`));
  const meta = [j.remote ? "remote" : null, j.seniority !== "unknown" ? j.seniority : null, j.location]
    .filter(Boolean).join(" · ");
  if (meta) card.append(el("div", "meta", meta));
  if (j.reason) card.append(el("p", "reason", j.reason));
  for (const a of [link(j.url, "HN post"), link(j.apply_url, "Apply link")]) if (a) card.append(a);
  return card;
}

function bubble(role, text) {
  const b = el("div", `msg ${role}`, text);
  document.querySelector("#empty")?.remove();
  log.append(b);
  b.scrollIntoView({ block: "end" });
  return b;
}

function showProfile(p) {
  const bits = [p.skills?.length ? p.skills.join(", ") : null, p.location, p.remote_pref, p.experience_level]
    .filter(Boolean);
  const box = document.querySelector("#profile");
  box.hidden = bits.length === 0;
  box.textContent = bits.length ? "Your profile: " + bits.join(" · ") : "";
}

function showResult(r) {
  const b = bubble("assistant", r.summary);
  if (r.note) b.append(el("div", "note", r.note));
  for (const j of r.jobs) b.append(jobCard(j));
  if (r.dropped?.length) b.append(el("div", "meta", `${r.dropped.length} suggestion(s) removed: not backed by search results.`));
  showProfile(r.profile || {});
}

async function ask(message) {
  bubble("user", message);
  send.disabled = true;
  const wait = bubble("assistant", "Searching…");
  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, session_id: sessionId }),
    });
    const data = await res.json().catch(() => ({}));
    wait.remove();
    if (!res.ok) {
      bubble("assistant", res.status === 422 ? "Messages must be 1 to 2000 characters." : "Something went wrong. Please try again.");
      return;
    }
    sessionId = data.session_id;
    try { localStorage.setItem("careerlens_session", sessionId); } catch (e) { /* ignore */ }
    showResult(data);
  } catch (e) {
    wait.remove();
    bubble("assistant", "Could not reach the server. Check your connection and try again.");
  } finally {
    send.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (ev) => {
  ev.preventDefault();
  const message = input.value.trim();
  if (!message || send.disabled) return;
  input.value = "";
  ask(message);
});

input.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); form.requestSubmit(); }
});

document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => ask(c.textContent)));

async function init() {
  try {
    const h = await (await fetch("/health")).json();
    const badge = document.querySelector("#mode");
    badge.hidden = false;
    badge.textContent = h.mode === "llm" ? "AI mode" : "Search only (no AI key configured)";
    badge.classList.toggle("search", h.mode !== "llm");
  } catch (e) { /* badge stays hidden */ }
  if (!sessionId) return;
  try {
    const res = await fetch(`/sessions/${encodeURIComponent(sessionId)}`);
    if (!res.ok) { sessionId = null; return; }
    const s = await res.json();
    for (const m of s.messages) bubble(m.role, m.content);  // past turns come back as plain text, without job cards
    showProfile(s.profile);
  } catch (e) { /* start fresh */ }
}
init();
