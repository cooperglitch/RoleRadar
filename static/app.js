const $ = (s) => document.querySelector(s);
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
};
const userId = store.get("rr_user") || Math.random().toString(36).slice(2, 14);
store.set("rr_user", userId);
let sessionId = null;

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function line(text, cls, who) {
  const p = document.createElement("p");
  p.className = `line ${cls}`;
  p.innerHTML = `<span class="who">${esc(who)}</span>`;
  p.appendChild(document.createTextNode(text));
  $("#log").appendChild(p);
  $("#log").scrollTop = $("#log").scrollHeight;
  return p;
}
function risk(j) {
  const s = j.ghost_score ?? 0;
  const [lvl, label] = s >= 0.5 ? ["high", "Likely ghost listing"] : s >= 0.3 ? ["mid", "Possibly stale"] : ["low", "Looks active"];
  const why = (j.ghost_reasons || []).join("; ");
  return `<span class="risk ${lvl}">${label}</span>${why ? `<span class="why">${esc(why)}</span>` : ""}`;
}
function renderCards(jobs) {
  if (!jobs.length) return;
  $("#count").textContent = `· ${jobs.length}`;
  $("#cards").innerHTML = jobs.map((j) => {
    const facts = [j.location_raw || "Location not listed", j.workplace !== "unknown" ? j.workplace : null,
                   j.seniority, j.salary, `posted ${(j.posted_at || j.first_seen_at || "").slice(0, 10)}`].filter(Boolean);
    return `<li>
      <div>
        <div class="co">${esc(j.company)} · #${j.id}</div>
        <div class="ttl"><a href="${esc(j.url)}" target="_blank" rel="noopener">${esc(j.title)}</a></div>
        <div class="facts">${facts.map((f) => `<span>${esc(f)}</span>`).join("")}</div>
        ${j.skills?.length ? `<div class="skills">${j.skills.slice(0, 8).map(esc).join(" · ")}</div>` : ""}
        <div>${risk(j)}</div>
        <div class="acts"><button data-job="${j.id}" data-s="1">Save</button><button data-job="${j.id}" data-s="-1">Not for me</button></div>
      </div></li>`;
  }).join("");
}
function renderProfile(p) {
  const bits = Object.entries(p || {}).filter(([, v]) => v && (!Array.isArray(v) || v.length))
    .map(([k, v]) => `${k.replaceAll("_", " ")}: ${Array.isArray(v) ? v.join(", ") : v}`);
  $("#profile").textContent = bits.length ? "Remembered · " + bits.join(" | ") : "";
}

$("#form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("#input").value.trim();
  if (!text) return;
  line(text, "me", "You");
  $("#input").value = "";
  $("#send").disabled = true;
  const pending = line("Going through the listings…", "them wait", "RoleRadar");
  try {
    const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, user_id: userId, session_id: sessionId }) });
    const isJson = (r.headers.get("content-type") || "").includes("application/json");
    const data = isJson ? await r.json() : null;
    if (!r.ok || !data) {
      throw new Error(data?.detail || (r.status >= 500
        ? "the server is busy or waking up. Please try again in a few seconds."
        : `request failed (${r.status})`));
    }
    sessionId = data.session_id;
    pending.className = "line them";
    pending.lastChild.textContent = data.reply || "(no reply)";
    if (data.tool_trace?.length) {
      const s = document.createElement("div");
      s.className = "steps";
      s.textContent = "steps: " + data.tool_trace.map((x) => x.tool.replaceAll("_", " ")).join(" → ");
      pending.appendChild(s);
    }
    renderCards(data.jobs || []);
    renderProfile(data.profile);
  } catch (err) {
    pending.className = "line err";
    pending.lastChild.textContent = "That didn't go through: " + err.message;
  } finally {
    $("#send").disabled = false;
    $("#input").focus();
  }
});
$("#input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#form").requestSubmit(); }
});
$("#cards").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-job]");
  if (!b) return;
  await fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_id: userId, job_id: +b.dataset.job, signal: +b.dataset.s }) });
  b.textContent = b.dataset.s === "1" ? "Saved" : "Hidden";
  b.classList.add("done");
});
$("#reset").addEventListener("click", async () => {
  await fetch(`/api/profile/${userId}`, { method: "DELETE" });
  sessionId = null;
  renderProfile({});
  line("Cleared. I no longer remember your preferences.", "them", "RoleRadar");
});
(async () => {
  try {
    const s = await (await fetch("/api/stats")).json();
    $("#stats").innerHTML = `<b>${s.open_jobs.toLocaleString()}</b> open roles · <b>${s.companies}</b> companies<br>` +
      `<b>${s.india_jobs.toLocaleString()}</b> in India · <b>${s.likely_ghost_jobs.toLocaleString()}</b> flagged as possibly stale`;
  } catch {}
})();
