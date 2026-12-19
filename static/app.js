/* DVA web front end: upload, live progress, combined verdict, per-module detail. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (v, d = 2) => (typeof v === "number" && isFinite(v) ? v.toFixed(d) : "—");
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  let file = null, pollTimer = null, cameras = [], currentJob = null;

  /* ── Tabs ─────────────────────────────────────────── */
  const VIEWS = ["home", "analyze", "history", "about"];
  $$(".tab").forEach((t) => t.addEventListener("click", () => showView(t.dataset.view)));
  $$("[data-goto]").forEach((b) => b.addEventListener("click", (e) => { e.preventDefault(); showView(b.dataset.goto); }));
  function showView(v, push = true) {
    if (!VIEWS.includes(v)) v = "home";
    $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === v));
    $$(".view").forEach((s) => s.classList.toggle("active", s.id === "view-" + v));
    if (push && location.hash !== "#" + v) history.pushState(null, "", "#" + v);
    window.scrollTo(0, 0);
    if (v === "history") loadHistory();
  }
  window.addEventListener("popstate", () => showView(location.hash.slice(1), false));

  /* ── Camera list (claimed-camera dropdown) ─────────── */
  async function loadCameras() {
    let r;
    try { r = await fetch("/api/cameras").then((r) => r.json()); } catch (_) { return; }
    cameras = r.cameras;
    const withFp = cameras.filter((c) => c.fingerprint && !c.ignored);
    const realFp = withFp.filter((c) => !c.ai_reference);
    const sel = $("#claimed"), keep = sel.value;
    sel.innerHTML = '<option value="">Infer from file name</option>' +
      realFp.map((c) => `<option value="${esc(c.name)}">${esc(c.name)}</option>`).join("");
    sel.value = keep;

    const msgs = [];
    if (!withFp.length) msgs.push(`No camera fingerprints found in ${r.fingerprints_dir}, so the PRNU check will be skipped. Copy your .npy/.json fingerprints there and restart.`);
    if (!r.ffmpeg) msgs.push("ffmpeg was not found, so the FFT check will fail. Set FFMPEG_PATH in config.py and restart the app.");
    const warn = $("#lib-warning");
    warn.hidden = !msgs.length;
    warn.textContent = msgs.join(" ");
  }

  /* ── Upload ───────────────────────────────────────── */
  const drop = $("#drop");
  function setFile(f) {
    file = f;
    drop.classList.toggle("has", !!f);
    $("#drop-main").textContent = f ? f.name : "Drop a video here or click to choose";
    $("#drop-sub").textContent = f ? `${(f.size / 1e6).toFixed(1)} MB · click to change` : $("#drop-sub").dataset.orig;
    $("#go").disabled = !f;
  }
  $("#drop-sub").dataset.orig = $("#drop-sub").textContent;
  $("#file").addEventListener("change", (e) => setFile(e.target.files[0] || null));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && setFile(e.dataTransfer.files[0]));

  $("#upload-form").addEventListener("submit", (e) => {
    e.preventDefault();
    if (!file) return;
    const fd = new FormData();
    fd.append("video", file);
    fd.append("claimed_camera", $("#claimed").value);
    fd.append("preset", $('input[name="preset"]:checked').value);
    resetRun(file.name);
    $("#go").disabled = true;

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/analyze");
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) $("#v-basis").textContent = ev.loaded >= ev.total ? "Checking the file…" : `Uploading… ${Math.round((ev.loaded / ev.total) * 100)}%`;
    };
    xhr.onload = () => {
      let r = {};
      try { r = JSON.parse(xhr.responseText); } catch (_) { }
      if (xhr.status !== 200) {
        $("#v-title").textContent = "Upload failed";
        $("#v-basis").textContent = r.error || `HTTP ${xhr.status}`;
        $("#verdict").className = "verdict ai";
        $("#go").disabled = false;
        return;
      }
      $("#v-basis").textContent = "Queued…";
      poll(r.job_id);
    };
    xhr.onerror = () => { $("#v-title").textContent = "Upload failed"; $("#go").disabled = false; };
    xhr.send(fd);
  });

  $("#again").addEventListener("click", () => {
    clearTimeout(pollTimer);
    $("#run").hidden = true;
    $("#upload-form").hidden = false;
    setFile(null);
    $("#file").value = "";
  });

  function resetRun(name) {
    clearTimeout(pollTimer);
    $("#upload-form").hidden = true;
    $("#run").hidden = false;
    $("#verdict").className = "verdict pending";
    $("#v-file").textContent = name;
    $("#v-title").textContent = "Analyzing…";
    $("#v-basis").textContent = "";
    $("#v-notes").innerHTML = "";
    $("#v-evidence").hidden = true;
    $("#v-actions").hidden = true;
    $("#prnu-detail").hidden = true;
    $("#intake").hidden = true;
    ["c2pa", "prnu", "fft"].forEach((m) => {
      const el = $("#mod-" + m);
      el.className = "mod";
      $(".chip", el).className = "chip";
      $(".chip", el).textContent = "waiting";
      $(".bar i", el).style.width = "0";
      $(".body", el).innerHTML = "";
    });
  }

  /* ── Polling & rendering ──────────────────────────── */
  async function poll(id) {
    let j;
    try { j = await fetch("/api/jobs/" + id).then((r) => { if (!r.ok) throw r; return r.json(); }); }
    catch (_) { pollTimer = setTimeout(() => poll(id), 2000); return; }
    currentJob = j;
    render(j);
    if (j.state !== "done" && j.state !== "error") pollTimer = setTimeout(() => poll(id), 1000);
    else { $("#go").disabled = false; }
  }

  const CHIP = {
    c2pa: { ai_generated: ["AI declared", "ai"], authentic: ["Trusted signature", "real"], signed_unverified: ["Signed · untrusted", ""],
      tampered: ["Tampered", "tamper"], no_manifest: ["No manifest", ""], error: ["Error", "ai"] },
    fft: { ai_generated: ["Leans AI", "ai"], authentic: ["Leans real", "real"], inconclusive: ["Hard cut", ""],
      not_applicable: ["Not applicable", ""], error: ["Error", "ai"] },
    prnu: { authentic: ["Camera match", "real"], ai_reference_match: ["AI set match", "ai"], ambiguous: ["Ambiguous", "tamper"], no_match: ["No match", ""],
      unavailable: ["No fingerprints", ""], error: ["Error", "ai"] },
  };

  function render(j) {
    $("#v-file").textContent = j.filename + (j.preset ? `  ·  PRNU ${j.preset}` : "");
    if (j.state === "queued") $("#v-basis").textContent = j.queue_position > 1 ? `Waiting in queue (#${j.queue_position})…` : "Starting…";
    if (j.state === "running" && !j.final) {
      const run = Object.entries(j.modules).find(([, m]) => m.state === "running");
      $("#v-basis").textContent = run ? `Running ${run[0].toUpperCase()}…` : "Running…";
    }
    if (j.state === "error") {
      $("#verdict").className = "verdict ai";
      $("#v-title").textContent = "Analysis failed";
      $("#v-basis").textContent = j.error || "";
    }

    if (j.intake) renderIntake(j.intake);

    for (const [m, s] of Object.entries(j.modules || {})) {
      const el = $("#mod-" + m), chip = $(".chip", el);
      if (s.state === "skipped") {
        el.className = "mod done skipped";
        chip.className = "chip";
        chip.textContent = "skipped";
        $(".bar i", el).style.width = "0";
        $(".msg", el).textContent = s.message || "Not run";
        $(".body", el).innerHTML = "";
        continue;
      }
      $(".bar i", el).style.width = (s.state === "done" ? 100 : (s.progress || 0) * 100) + "%";
      if (s.state === "running") {
        chip.className = "chip running";
        chip.textContent = m === "prnu" && s.progress ? `running · ${Math.round(s.progress * 100)}%` : "running";
        $(".msg", el).textContent = s.message || "Working…";
      }
      if (s.state === "done" && s.result && !el.classList.contains("done")) {
        el.classList.add("done");
        const [label, tone] = (CHIP[m] || {})[s.result.status] || [s.result.status, ""];
        chip.className = "chip " + tone;
        chip.textContent = label;
        $(".msg", el).textContent = s.result.verdict;
        $(".body", el).innerHTML = ({ c2pa: bodyC2pa, fft: bodyFft, prnu: bodyPrnu }[m])(s.result);
        if (m === "prnu") renderPrnuDetail(j.id, s.result);
      }
    }

    if (j.final) renderFinal(j);
  }

  function renderFinal(j) {
    const f = j.final;
    $("#verdict").className = "verdict " + f.tone;
    $("#v-title").textContent = f.title;
    $("#v-basis").textContent = f.basis;
    $("#v-notes").innerHTML = f.notes.map((n) => `<li>${esc(n)}</li>`).join("");
    const W = { strong: 3, moderate: 2, weak: 1, none: 0 };
    const D = { real: "Real", ai: "AI", tamper: "Tampering", neutral: "Nothing" };
    $("#v-evidence tbody").innerHTML = f.evidence.map((e) => `
      <tr><td>${esc(e.module)}</td><td>${esc(e.finding)}</td>
      <td><span class="dir ${e.direction}">${D[e.direction] || e.direction}</span></td>
      <td><span class="weight w${W[e.strength]}"><i></i><i></i><i></i></span><span>${esc(e.strength)}</span></td></tr>`).join("");
    $("#v-evidence").hidden = !f.evidence.length;
    $("#v-actions").hidden = false;
    $("#dl-json").href = `/api/jobs/${j.id}/files/report.json?dl=1`;
    const arts = (((j.modules || {}).prnu || {}).result || {}).details?.artifacts || [];
    const txt = arts.find((a) => a.endsWith("_ranking.txt"));
    $("#dl-txt").hidden = !txt;
    if (txt) $("#dl-txt").href = `/api/jobs/${j.id}/files/${encodeURIComponent(txt)}?dl=1`;
  }

  const INTAKE_CHIP = { passed: ["passed", "real"], warning: ["accepted with warning", "tamper"], rejected: ["rejected", "ai"] };
  const MARK = { pass: "✓", warn: "!", fail: "✕", skip: "–" };
  function renderIntake(c) {
    const el = $("#intake"), [label, tone] = INTAKE_CHIP[c.status] || [c.status, ""];
    el.hidden = false;
    el.className = "intake " + c.status;
    $(".chip", el).className = "chip " + tone;
    $(".chip", el).textContent = label;
    $(".intake-reason", el).textContent = c.status === "warning" ? c.reason : "";
    $(".checks", el).innerHTML = (c.checks || []).map((k) =>
      `<li class="${esc(k.result)}"><span class="mk">${MARK[k.result] || ""}</span><b>${esc(k.name)}</b><span>${esc(k.detail)}</span></li>`).join("");
    const f = c.facts || {};
    const size = f.size_bytes === undefined ? "" : f.size_bytes >= 1e5 ? (f.size_bytes / 1e6).toFixed(2) + " MB" : f.size_bytes.toLocaleString() + " bytes";
    $(".intake-facts", el).outerHTML = kv([["Size", size], ["Container", f.container], ["SHA-256", f.sha256]])
      .replace('class="kv"', 'class="kv intake-facts"');
  }

  const kv = (rows) => `<dl class="kv">${rows.filter((r) => r[1] !== undefined && r[1] !== null && r[1] !== "")
    .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
  const errBox = (r) => (r.error ? `<div class="err">${esc(r.error)}</div>` : "");

  function bodyC2pa(r) {
    const d = r.details || {};
    if (r.status === "no_manifest") return `<div class="caveat">${esc(d.explanation || "")}</div>` + errBox(r);
    return kv([
      ["Signer", d.signer], ["Signed", d.issued], ["Generator", d.generator],
      ["AI model", d.ai_model], ["Trusted", d.signer_trusted === null ? "" : d.signer_trusted ? "yes" : "no"],
      ["Actions", (d.actions || []).join(", ")], ["Ingredients", (d.ingredients || []).join(", ")],
      ["Problems", (d.problems || []).join(", ")],
    ]) + (d.explanation ? `<div class="caveat">${esc(d.explanation)}</div>` : "") + errBox(r);
  }

  function bodyFft(r) {
    const d = r.details || {};
    if (typeof d.slope !== "number") return (d.reason ? `<div class="caveat">${esc(d.reason)}</div>` : "") + errBox(r);
    return kv([["Slope", num(d.slope, 4)], ["Cutoff", num(d.threshold, 4)], ["Margin", (d.margin >= 0 ? "+" : "") + num(d.margin, 4)]]) +
      `<div class="gauge">${fftGauge(d.slope, d.threshold)}</div><div class="caveat">${esc(d.note)}</div>` + errBox(r);
  }

  function fftGauge(slope, th) {
    const W = 320, span = 0.3, lo = th - span, hi = th + span;
    const x = (v) => 10 + ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (W - 20);
    const sx = x(slope), tx = x(th), ai = css("--ai"), real = css("--real"), mut = css("--muted");
    return `<svg viewBox="0 0 ${W} 64" role="img" aria-label="Slope ${num(slope, 3)} against cutoff ${num(th, 3)}">
      <rect x="10" y="26" width="${tx - 10}" height="6" rx="3" fill="${ai}" opacity=".35"/>
      <rect x="${tx}" y="26" width="${W - 10 - tx}" height="6" rx="3" fill="${real}" opacity=".35"/>
      <line x1="${tx}" x2="${tx}" y1="18" y2="40" stroke="${mut}" stroke-dasharray="3 3"/>
      <text x="${tx}" y="54" fill="${mut}" font-size="10" text-anchor="middle">cutoff ${num(th, 3)}</text>
      <text x="10" y="54" fill="${ai}" font-size="10">← AI</text>
      <text x="${W - 10}" y="54" fill="${real}" font-size="10" text-anchor="end">real →</text>
      <circle cx="${sx}" cy="29" r="7" fill="${slope < th ? ai : real}" stroke="#0f1216" stroke-width="2"/>
      <text x="${sx}" y="12" fill="currentColor" font-size="11" font-weight="600" text-anchor="middle">${num(slope, 3)}</text></svg>`;
  }

  function bodyPrnu(r) {
    const d = r.details || {};
    if (r.status === "unavailable" || r.status === "error") return errBox(r) + (r.status === "unavailable" ? `<div class="caveat">Copy your camera fingerprints (.npy + .json) into data\\fingerprints and restart the app.</div>` : "");
    return kv([
      ["Best match", d.best_match], ["Avg PCE", num(d.best_score)], ["Threshold", num(d.pce_threshold, 1)],
      ["Score gap", num(d.score_gap, 1) + "% · " + (d.gap_strength || "")],
      ["Authenticity", num(d.authenticity_score) + "% (" + d.authenticity_verdict + ")"],
      ["Compared", `${d.cameras_compared} camera(s)`],
    ]) + `<div class="caveat">${esc(d.attribution_verdict)}</div>`;
  }

  /* ── PRNU charts ──────────────────────────────────── */
  function renderPrnuDetail(jobId, r) {
    const d = r.details || {};
    if (!d.ranked || !d.ranked.length) return;
    $("#prnu-detail").hidden = false;
    $("#prnu-sub").textContent = `Average PCE of the ${Math.min(5, d.ranked.length)} closest of ${d.ranked.length} reference cameras. ` +
      `Threshold ${num(d.pce_threshold, 1)}; ${d.ranked[0].frames_analyzed} frames analyzed.`;
    $("#rank-chart").innerHTML = rankChart(d.ranked, d.pce_threshold);

    const pick = $("#frame-pick");
    const show = (cam) => {
      const c = d.ranked.find((x) => x.camera === cam);
      $("#frame-cam").textContent = cam;
      $$("button", pick).forEach((b) => b.classList.toggle("on", b.dataset.cam === cam));
      $("#frame-chart").innerHTML = frameChart(c.pce_scores || [], d.pce_threshold);
    };
    pick.innerHTML = d.ranked.slice(0, 5).map((c) => `<button type="button" data-cam="${esc(c.camera)}">${esc(c.camera)}</button>`).join("");
    $$("button", pick).forEach((b) => b.addEventListener("click", () => show(b.dataset.cam)));
    show(d.ranked[0].camera);

    const ct = d.claimed_test;
    $("#claimed-box").innerHTML = ct ? `<div class="claim">
        <h4>Claimed source${d.claimed_source ? ` (from ${esc(d.claimed_source === "user" ? "your selection" : "file name")})` : ""}</h4>
        <div class="hv ${esc(ct.status)}">${esc(ct.status)}</div>
        <p><b>${esc(ct.claimed_camera)}</b></p><p>${esc(ct.summary)}</p></div>`
      : `<div class="claim"><h4>Claimed source</h4><div class="hv UNTESTED">None</div>
         <p>No claimed camera was selected and none could be read from the file name, so only the open ranking applies.</p></div>`;
  }

  function rankChart(ranked, th) {
    const rows = ranked.slice(0, 5), rowH = 30, padL = 170, padR = 150, W = 900;
    const H = rows.length * rowH + 30;
    const max = Math.max(th * 1.25, ...rows.map((r) => r.pce_avg)) * 1.05;
    const x = (v) => padL + (Math.max(0, v) / max) * (W - padL - padR);
    const real = css("--real"), warn = css("--tamper"), mut = css("--faint"), txt = css("--text");
    const bars = rows.map((r, i) => {
      const y = i * rowH + 6, col = r.pce_avg >= th ? real : r.pce_avg >= 30 ? warn : mut;
      return `<text x="${padL - 12}" y="${y + 15}" fill="${txt}" font-size="12.5" text-anchor="end">${r.ai_reference ? "[AI] " : ""}${esc(r.camera.length > 20 ? r.camera.slice(0, 19) + "…" : r.camera)}</text>
        <rect x="${padL}" y="${y + 3}" width="${Math.max(2, x(r.pce_avg) - padL)}" height="18" rx="3" fill="${col}" opacity="${i ? 0.65 : 1}"/>
        <text x="${x(r.pce_avg) + 8}" y="${y + 16}" fill="${txt}" font-size="12" font-family="ui-monospace,monospace">${num(r.pce_avg)}
          <tspan fill="${mut}"> · ${Math.round(r.match_ratio * 100)}% frames</tspan></text>`;
    }).join("");
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Camera ranking by average PCE">${bars}
      <line x1="${x(th)}" x2="${x(th)}" y1="0" y2="${H - 22}" stroke="${txt}" stroke-dasharray="4 4" opacity=".6"/>
      <text x="${x(th)}" y="${H - 6}" fill="${mut}" font-size="11" text-anchor="middle">threshold ${num(th, 0)}</text></svg>`;
  }

  function frameChart(scores, th) {
    if (!scores.length) return '<p class="empty">No frame scores.</p>';
    const W = 620, H = 210, pl = 46, pr = 10, pt = 10, pb = 26;
    const lo = Math.min(0, ...scores), hi = Math.max(th * 1.3, ...scores) * 1.05;
    const x = (i) => pl + (scores.length === 1 ? 0.5 : i / (scores.length - 1)) * (W - pl - pr);
    const y = (v) => pt + (1 - (v - lo) / (hi - lo)) * (H - pt - pb);
    const real = css("--real"), ai = css("--ai"), mut = css("--faint"), acc = css("--accent");
    const ticks = [lo, (lo + hi) / 2, hi].map((v) => `<text x="${pl - 8}" y="${y(v) + 4}" fill="${mut}" font-size="10.5" text-anchor="end">${Math.round(v)}</text>
        <line x1="${pl}" x2="${W - pr}" y1="${y(v)}" y2="${y(v)}" stroke="#222832"/>`).join("");
    const pts = scores.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    const dots = scores.length <= 120 ? scores.map((v, i) => `<circle cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="2.6" fill="${v >= th ? real : ai}"/>`).join("") : "";
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="PCE per frame">${ticks}
      <line x1="${pl}" x2="${W - pr}" y1="${y(th)}" y2="${y(th)}" stroke="${css("--tamper")}" stroke-dasharray="5 4"/>
      <text x="${W - pr}" y="${y(th) - 5}" fill="${css("--tamper")}" font-size="10.5" text-anchor="end">threshold ${num(th, 0)}</text>
      <polyline points="${pts}" fill="none" stroke="${acc}" stroke-width="1.5" opacity=".8"/>${dots}
      <text x="${(W + pl) / 2}" y="${H - 4}" fill="${mut}" font-size="10.5" text-anchor="middle">frame (${scores.length} sampled)</text></svg>`;
  }

  /* ── History ──────────────────────────────────────── */
  async function loadHistory() {
    const { history } = await fetch("/api/history").then((r) => r.json());
    const ul = $("#history");
    ul.innerHTML = history.length ? history.map((h) => `<li data-id="${esc(h.id)}"><span class="dot ${esc(h.tone)}"></span>
      <span class="name">${esc(h.filename)}</span><span>${esc(h.title)}</span>
      <span class="when">${new Date(h.created * 1000).toLocaleString()}</span></li>`).join("")
      : '<li class="empty">No finished analyses yet.</li>';
    $$("li[data-id]", ul).forEach((li) => li.addEventListener("click", () => {
      showView("analyze");
      resetRun("");
      poll(li.dataset.id);
    }));
  }

  showView(location.hash.slice(1) || "home", false);
  loadCameras();
})();
