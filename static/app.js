(() => {
  const $ = (id) => document.getElementById(id);
  const state = {
    sourceMode: "url",
    clipCount: 3,
    minLen: 30,
    maxLen: 60,
    aspect: "9:16",
    layout: "split_70_30",
    style: "yellow",
    filter: "all",
    folderFilter: "__all__",
    searchQuery: "",
    folderTarget: null,
    jobs: [],
    lastEnv: null,
    promptedSetup: false,
    thumbTarget: null,
    editTarget: null,
    publishTarget: null,
    setupTimer: null,
    stageIdx: 0,
    stageTimer: null,
    expandedJobs: {},
    thumbUseAuto: true,
    watchTarget: null,
    rerunTarget: null,
    lastJobsSig: "",
  };

  function toast(msg, kind = "info") {
    const wrap = $("toastWrap");
    if (!wrap) return;
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = String(msg || "");
    wrap.appendChild(el);
    setTimeout(() => { el.style.opacity = "0"; el.style.transition = "opacity 0.2s"; setTimeout(() => el.remove(), 220); }, 3600);
  }

  let watchToken = 0;

  function stopVideoHard(v) {
    if (!v) return;
    try {
      v.muted = true;
      v.pause();
      v.currentTime = 0;
      v.removeAttribute("src");
      v.removeAttribute("poster");
      v.load();
    } catch (_) {}
  }

  function openModal(id) { $(id).classList.remove("hidden"); }
  function closeModal(id) {
    $(id).classList.add("hidden");
    if (id === "watchModal") {
      watchToken += 1;
      stopVideoHard($("watchVideo"));
      state.watchTarget = null;
    }
  }

  function openWatchModal(jid, idx) {
    const job = state.jobs.find((j) => j.id === jid);
    const clips = job?.clips || [];
    const pos = clips.findIndex((c) => c.index === Number(idx));
    if (pos < 0) return;
    const clip = clips[pos];
    // Pause any inline videos behind the theater modal
    document.querySelectorAll(".clip-card video").forEach((el) => { try { el.pause(); } catch (_) {} });
    const token = ++watchToken;
    state.watchTarget = { jid, idx: clip.index, pos, total: clips.length };
    const score = Math.round(Number(clip.score || 0));
    const dur = Math.round(Number(clip.length || (clip.end - clip.start) || 0));
    $("wRank").textContent = `#${pos + 1} / ${clips.length}`;
    $("wDur").textContent = `${dur}s`;
    $("wLayout").textContent = formatLayoutLabel(clip.layout_used);
    $("wScore").textContent = `${score}`;
    $("wScore").style.color = score >= 80 ? "#22c55e" : score >= 60 ? "#f59e0b" : "#ef4444";
    $("wTitle").textContent = clip.title || `Clip ${pos + 1}`;
    const hookEl = $("wHook");
    if (clip.hook) {
      hookEl.querySelector("b").textContent = clip.hook;
      hookEl.classList.remove("hidden");
    } else {
      hookEl.classList.add("hidden");
    }
    $("wReason").textContent = clip.reason || clip.description || "";
    const vid = $("watchVideo");
    vid.muted = false;
    vid.loop = $("wLoopToggle").checked;
    vid.poster = clip.thumbnail_url || "";
    vid.src = clip.video_url;
    const playPromise = vid.play();
    if (playPromise && typeof playPromise.then === "function") {
      playPromise.then(() => {
        if (token !== watchToken) stopVideoHard(vid);
      }).catch(() => {});
    }
    $("btnWatchPrev").disabled = pos <= 0;
    $("btnWatchNext").disabled = pos >= clips.length - 1;
    openModal("watchModal");
  }

  function stepWatchModal(delta) {
    if (!state.watchTarget) return;
    const job = state.jobs.find((j) => j.id === state.watchTarget.jid);
    const clips = job?.clips || [];
    const nextPos = state.watchTarget.pos + delta;
    if (nextPos >= 0 && nextPos < clips.length) {
      openWatchModal(state.watchTarget.jid, clips[nextPos].index);
    }
  }

  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => closeModal(btn.dataset.close));
  });

  function setActive(selector, attr, val) {
    document.querySelectorAll(selector).forEach((el) => {
      el.classList.toggle("active", el.dataset[attr] === String(val));
    });
  }

  // ---------- Live Animated Caption Cards ("THIS IS HOW") ----------
  const CAPTION_SPECS = {
    yellow: { font: "'Arial Black', sans-serif", size: "8.2px", active: "#FFF600", upper: true, reveal: false, italic: false, weight: 900 },
    green: { font: "'Arial Black', sans-serif", size: "8.2px", active: "#4DFF5C", upper: true, reveal: false, italic: false, weight: 900 },
    beast: { font: "'Bangers', sans-serif", size: "13px", active: "#FFF600", upper: true, reveal: false, italic: true, weight: 400 },
    anton: { font: "'Anton', sans-serif", size: "12.5px", active: "#FF3B3B", upper: true, reveal: false, italic: false, weight: 400 },
    bebas: { font: "'Bebas Neue', sans-serif", size: "13px", active: "#00E6FF", upper: true, reveal: false, italic: false, weight: 400 },
    clean: { font: "Arial, sans-serif", size: "9.8px", active: "#7AD2FF", upper: false, reveal: false, italic: false, weight: 700 },
    reveal: { font: "'Poppins ExtraBold', sans-serif", size: "10.5px", active: "#FFE100", upper: false, reveal: true, italic: false, weight: 800 },
  };
  const CARD_WORDS = ["this", "is", "how"];

  function renderCaptionStage() {
    document.querySelectorAll("[data-cap-preview]").forEach((el) => {
      const id = el.dataset.capPreview;
      const spec = CAPTION_SPECS[id] || CAPTION_SPECS.yellow;
      const activeIdx = state.stageIdx % CARD_WORDS.length;
      const italic = spec.italic ? "font-style:italic;" : "";
      el.innerHTML = CARD_WORDS.map((raw, i) => {
        if (spec.reveal && i > activeIdx) return "";
        const txt = spec.upper ? raw.toUpperCase() : raw;
        const isAct = i === activeIdx;
        const color = isAct ? spec.active : "#FFFFFF";
        return `<span class="cap-word ${isAct ? "is-active" : ""}" style="font-family:${spec.font};font-size:${spec.size};color:${color};font-weight:${spec.weight};${italic}">${txt}</span>`;
      }).join("");
    });
  }

  function startCaptionStage() {
    clearInterval(state.stageTimer);
    state.stageIdx = 1; // Starts on "IS" just like the reference screenshot
    renderCaptionStage();
    state.stageTimer = setInterval(() => {
      state.stageIdx = (state.stageIdx + 1) % CARD_WORDS.length;
      renderCaptionStage();
    }, 650);
  }

  // ---------- Window Controls ----------
  function bindWindowControls() {
    const safeCall = (fn) => () => {
      if (window.pywebview?.api?.[fn]) window.pywebview.api[fn]();
      else if (fn === "close_window") window.close();
    };
    $("macClose").addEventListener("click", safeCall("close_window"));
    $("macMin").addEventListener("click", safeCall("minimize_window"));
    $("macMax").addEventListener("click", safeCall("toggle_maximize"));
    $("winClose").addEventListener("click", safeCall("close_window"));
    $("winMin").addEventListener("click", safeCall("minimize_window"));
    $("winMax").addEventListener("click", safeCall("toggle_maximize"));
  }
  bindWindowControls();

  // ---------- Settings Tabs ----------
  document.querySelectorAll("[data-st-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.stTab;
      document.querySelectorAll("[data-st-tab]").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll("[data-st-panel]").forEach((p) => p.classList.toggle("hidden", p.dataset.stPanel !== target));
    });
  });

  // ---------- Sidebar Selectors ----------
  document.querySelectorAll("[data-source]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.sourceMode = btn.dataset.source;
      setActive("[data-source]", "source", state.sourceMode);
      $("panelUrl").classList.toggle("hidden", state.sourceMode !== "url");
      $("panelFile").classList.toggle("hidden", state.sourceMode !== "file");
    });
  });
  document.querySelectorAll("[data-clips]").forEach((btn) => {
    btn.addEventListener("click", () => { state.clipCount = Number(btn.dataset.clips); setActive("[data-clips]", "clips", state.clipCount); });
  });
  document.querySelectorAll("[data-len]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [lo, hi] = btn.dataset.len.split(",").map(Number);
      state.minLen = lo; state.maxLen = hi;
      setActive("[data-len]", "len", btn.dataset.len);
    });
  });
  document.querySelectorAll("[data-aspect]").forEach((btn) => {
    btn.addEventListener("click", () => { state.aspect = btn.dataset.aspect; setActive("[data-aspect]", "aspect", state.aspect); });
  });
  document.querySelectorAll("[data-layout]").forEach((btn) => {
    btn.addEventListener("click", () => { state.layout = btn.dataset.layout; setActive("[data-layout]", "layout", state.layout); });
  });
  document.querySelectorAll("[data-style]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.style = btn.dataset.style;
      setActive("[data-style]", "style", state.style);
      startCaptionStage();
    });
  });
  $("optKeywords").addEventListener("change", renderCaptionStage);
  $("optEmoji").addEventListener("change", renderCaptionStage);

  document.querySelectorAll("[data-filter]").forEach((btn) => {
    btn.addEventListener("click", () => { state.filter = btn.dataset.filter; setActive("[data-filter]", "filter", state.filter); renderJobs(); });
  });

  const PRESETS = {
    gaming_70_30: { layout: "split_70_30", aspect: "9:16", trim: false },
    streamer_50_50: { layout: "split_50_50", aspect: "9:16", trim: false },
    cam_top_30_70: { layout: "cam_top_30_70", aspect: "9:16", trim: false },
    podcast: { layout: "podcast", aspect: "9:16", trim: true },
    talking_head: { layout: "fill", aspect: "9:16", trim: true },
  };
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      state.layout = p.layout; state.aspect = p.aspect;
      $("optTrim").checked = p.trim;
      setActive("[data-layout]", "layout", p.layout);
      setActive("[data-aspect]", "aspect", p.aspect);
    });
  });

  // ---------- Helpers ----------
  async function apiJson(url, opts) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
    return data;
  }

  function uploadWithProgress(url, formData, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", url, true);
      xhr.responseType = "json";
      xhr.upload.addEventListener("progress", (ev) => {
        if (ev.lengthComputable && typeof onProgress === "function") {
          onProgress(ev.loaded, ev.total);
        }
      });
      xhr.addEventListener("load", () => {
        let data = xhr.response;
        if (typeof data === "string") {
          try { data = JSON.parse(data); } catch { data = {}; }
        }
        data = data || {};
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(data);
        } else {
          reject(new Error(data.detail || `Upload failed (${xhr.status})`));
        }
      });
      xhr.addEventListener("error", () => reject(new Error("Upload failed: connection to ClipHell server lost.")));
      xhr.addEventListener("abort", () => reject(new Error("Upload cancelled.")));
      xhr.send(formData);
    });
  }

  function downloadFile(url, filename) {
    if (window.pywebview?.api?.save_url) { window.pywebview.api.save_url(url, filename); return; }
    const a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); a.remove();
  }

  function filterNetscapeCookies(text) {
    const out = ["# Netscape HTTP Cookie File"];
    for (const line of text.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const cols = trimmed.split("\t");
      if (cols.length < 7) continue;
      const domain = cols[0].toLowerCase();
      if (domain.includes("youtube.com") || domain.includes("google.com")) out.push(cols.slice(0, 7).join("\t"));
    }
    return out.join("\n") + "\n";
  }

  function formatLayoutLabel(key) {
    const map = {
      split_30_70: "Split 30/70",
      cam_top_30_70: "Split 30/70",
      split_70_30: "Streamer 70/30",
      streamer_70_30: "Streamer 70/30",
      split_40_60: "Split 40/60",
      split_50_50: "Streamer 50/50",
      streamer_50_50: "Streamer 50/50",
      cam_top_50_50: "Cam Top 50/50",
      fill: "Fill Speaker",
      fit: "Fit",
      podcast: "Podcast",
      source: "Original",
    };
    return map[String(key || "").toLowerCase()] || String(key || "");
  }

  function closeAllClipMenus() {
    document.querySelectorAll(".clip-menu.open").forEach((m) => m.classList.remove("open"));
  }

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".clip-more-wrap")) closeAllClipMenus();
  });

  function fillRerunForm(opts, folder = "") {
    const o = opts || {};
    $("rrClipCount").value = String(o.clip_count || 3);
    const minL = Number(o.min_len || 30);
    const maxL = Number(o.max_len || 60);
    const lenKey = `${Math.round(minL)}-${Math.round(maxL)}`;
    $("rrLength").value = ["15-30", "30-60", "45-60", "60-90"].includes(lenKey) ? lenKey : "30-60";
    $("rrAspect").value = o.aspect || "9:16";
    $("rrLayout").value = o.layout || "auto";
    $("rrStyle").value = o.style || "yellow";
    $("rrPrompt").value = o.prompt || "";
    $("rrFolder").value = folder || "";
    $("rrStart").value = o.start_time != null ? String(o.start_time) : "";
    $("rrEnd").value = o.end_time != null ? String(o.end_time) : "";
    $("rrHook").checked = o.hook !== false;
    $("rrHighlight").checked = o.highlight_keywords !== false;
    $("rrEmoji").checked = Boolean(o.emoji);
    $("rrTrim").checked = Boolean(o.trim_pauses);
    $("rrThumb").checked = o.thumbnail !== false;
  }

  function openRerunModal(jid) {
    const job = state.jobs.find((j) => j.id === jid);
    if (!job) return;
    state.rerunTarget = jid;
    $("rrJobTitle").textContent = job.title || job.url || jid;
    const txBadge = $("rrTranscriptBadge");
    if (job.has_transcript) {
      txBadge.textContent = "Transcript cached · auto-cleaned";
      txBadge.className = "state-pill ok";
    } else {
      txBadge.textContent = "Will transcribe with Whisper";
      txBadge.className = "state-pill warn";
    }
    fillRerunForm(job.options || {}, job.folder || "");
    $("rrFreshTx").checked = !job.has_transcript;
    $("rrKeepOld").checked = false;
    openModal("rerunModal");
  }

  function escapeHtml(str) {
    return String(str || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function allFoldersFromJobs() {
    const counts = new Map();
    for (const j of state.jobs) {
      const f = String(j.folder || "").trim();
      if (f) counts.set(f, (counts.get(f) || 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }

  function renderFolderBar() {
    const entries = allFoldersFromJobs();
    const dl = $("folderOptions");
    if (dl) {
      dl.innerHTML = entries.map(([name]) => `<option value="${escapeHtml(name)}"></option>`).join("");
    }
    const strip = $("folderStrip");
    if (!strip) return;
    if (!entries.length) {
      strip.classList.add("hidden");
      strip.innerHTML = "";
      if (state.folderFilter !== "__all__") state.folderFilter = "__all__";
      return;
    }
    // Reset if the selected folder was cleared/deleted
    if (state.folderFilter !== "__all__" && state.folderFilter !== "__none__" && !entries.some(([n]) => n === state.folderFilter)) {
      state.folderFilter = "__all__";
    }
    const uncatCount = state.jobs.filter((j) => !String(j.folder || "").trim()).length;
    const pills = [
      `<button class="folder-pill ${state.folderFilter === "__all__" ? "active" : ""}" data-ff="__all__" type="button">All <em>${state.jobs.length}</em></button>`,
      ...entries.map(([name, cnt]) =>
        `<button class="folder-pill ${state.folderFilter === name ? "active" : ""}" data-ff="${escapeHtml(name)}" type="button">${escapeHtml(name)} <em>${cnt}</em></button>`
      ),
    ];
    if (uncatCount > 0) {
      pills.push(`<button class="folder-pill ${state.folderFilter === "__none__" ? "active" : ""}" data-ff="__none__" type="button">Uncategorized <em>${uncatCount}</em></button>`);
    }
    strip.innerHTML = pills.join("");
    strip.classList.remove("hidden");
    strip.querySelectorAll("[data-ff]").forEach((b) =>
      b.addEventListener("click", () => {
        state.folderFilter = b.dataset.ff;
        renderJobs();
      })
    );
  }

  function openFolderModal(jid) {
    const job = state.jobs.find((j) => j.id === jid);
    if (!job) return;
    state.folderTarget = jid;
    $("fmJobTitle").textContent = job.title || job.url || jid;
    $("fmInput").value = job.folder || "";
    const entries = allFoldersFromJobs();
    const wrap = $("fmQuickWrap");
    const chips = $("fmQuickChips");
    if (entries.length) {
      chips.innerHTML = entries
        .map(([name]) => `<button class="chip" data-pick-folder="${escapeHtml(name)}" type="button">${escapeHtml(name)}</button>`)
        .join("");
      wrap.classList.remove("hidden");
      chips.querySelectorAll("[data-pick-folder]").forEach((b) =>
        b.addEventListener("click", () => { $("fmInput").value = b.dataset.pickFolder; })
      );
    } else {
      wrap.classList.add("hidden");
    }
    openModal("folderModal");
    setTimeout(() => $("fmInput").focus(), 40);
  }

  async function saveJobFolder(jid, folderName) {
    try {
      await apiJson(`/api/jobs/${jid}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folder: String(folderName || "").trim() }),
      });
      closeModal("folderModal");
      toast(folderName ? `Moved to "${folderName}"` : "Removed from folder", "ok");
      await refreshJobs(true);
    } catch (err) {
      toast(err.message, "err");
    }
  }

  // ---------- Jobs ----------
  function renderJobs() {
    const list = $("jobsList");
    renderFolderBar();
    const totalClips = state.jobs.reduce((acc, j) => acc + (j.clips?.length || 0), 0);
    const q = state.searchQuery.trim().toLowerCase();

    const visible = state.jobs.filter((j) => {
      if (state.filter === "active" && !(j.status === "queued" || j.status === "running")) return false;
      if (state.filter === "ready" && j.status !== "ready") return false;
      if (state.filter === "failed" && j.status !== "failed") return false;
      const jf = String(j.folder || "").trim();
      if (state.folderFilter === "__none__" && jf) return false;
      if (state.folderFilter !== "__all__" && state.folderFilter !== "__none__" && jf !== state.folderFilter) return false;
      if (q) {
        const hay = [
          j.title, j.url, jf, j.selection,
          ...(j.clips || []).flatMap((c) => [c.title, c.hook, c.reason, ...(c.hashtags || [])]),
        ].join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    const shownClips = visible.reduce((acc, j) => acc + (j.clips?.length || 0), 0);
    $("libraryMeta").textContent = (state.folderFilter !== "__all__" || q)
      ? `${visible.length} of ${state.jobs.length} video${state.jobs.length === 1 ? "" : "s"} · ${shownClips} clip${shownClips === 1 ? "" : "s"}`
      : `${state.jobs.length} video${state.jobs.length === 1 ? "" : "s"} · ${totalClips} clip${totalClips === 1 ? "" : "s"}`;

    if (!visible.length) {
      list.innerHTML = `<div class="job-card muted">${state.jobs.length ? "No jobs match this folder or search filter." : "No jobs yet. Paste a YouTube URL or upload a local video, then click <strong>Generate Clips</strong>."}</div>`;
      return;
    }

    list.innerHTML = visible.map((job, jobIdx) => {
      const isActive = job.status === "queued" || job.status === "running";
      const scoreColor = (s) => (s >= 80 ? "#22c55e" : s >= 60 ? "#f59e0b" : "#ef4444");
      const clipList = job.clips || [];
      const clipsHtml = clipList.map((c, i) => {
        const sc = Math.round(Number(c.score || 0));
        const dur = Math.round(Number(c.length || (c.end - c.start) || 0));
        const tags = (c.hashtags || []).map((h) => `#${escapeHtml(String(h).replace(/^#+/, ""))}`).join(" ");
        const vidCls = (c.width && c.height) ? (c.width > c.height ? "wide" : (c.width === c.height ? "square" : "tall")) : "tall";
        const layoutLabel = formatLayoutLabel(c.layout_used);
        const videoSrc = `${escapeHtml(c.video_url)}#t=0.8`;
        return `
        <div class="clip-card">
          <button class="clip-vid ${vidCls} clip-play-tile" data-watch="${job.id}:${c.index}" type="button" title="Watch clip live">
            <video src="${videoSrc}" preload="metadata" muted playsinline ${c.thumbnail_url ? `poster="${escapeHtml(c.thumbnail_url)}"` : ""}></video>
            <span class="play-circle" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor"><path d="M8 5.5v13l11-6.5z"/></svg>
            </span>
          </button>
          <div class="clip-body">
            <div class="clip-meta">
              <span class="clip-rank">#${i + 1}</span>
              <span class="clip-pill">${dur}s</span>
              ${layoutLabel ? `<span class="clip-pill">${escapeHtml(layoutLabel)}</span>` : ""}
              <span class="score-box">
                <span class="score-meter"><i style="width:${Math.min(100, sc)}%;background:${scoreColor(sc)}"></i></span>
                <b style="color:${scoreColor(sc)}">${sc}</b>
              </span>
            </div>
            <h4 class="clip-title">${escapeHtml(c.title)}</h4>
            ${c.hook ? `<p class="clip-hook"><span>Hook</span>${escapeHtml(c.hook)}</p>` : ""}
            ${c.reason ? `<p class="clip-desc">${escapeHtml(c.reason)}</p>` : (c.description ? `<p class="clip-desc">${escapeHtml(c.description)}</p>` : "")}
            ${tags ? `<div class="clip-tags">${tags}</div>` : ""}
            <div class="clip-actions">
              <button class="clip-cta" data-dl="${escapeHtml(c.video_url)}" data-name="${escapeHtml(c.filename)}" type="button">Download</button>
              <button class="clip-btn" data-thumb="${job.id}:${c.index}" type="button">Thumbnail</button>
              <button class="clip-btn" data-pub="${job.id}:${c.index}" type="button">Post</button>
              <div class="clip-more-wrap">
                <button class="clip-more-btn" data-more-toggle="${job.id}:${c.index}" type="button" title="More actions" aria-label="More actions">⋯</button>
                <div class="clip-menu" role="menu">
                  <button type="button" role="menuitem" data-watch="${job.id}:${c.index}">Watch live</button>
                  <button type="button" role="menuitem" data-copy="${job.id}:${c.index}">Copy text</button>
                  <button type="button" role="menuitem" data-edit="${job.id}:${c.index}">Edit clip</button>
                  <button type="button" role="menuitem" class="danger" data-del-clip="${job.id}:${c.index}">Delete clip</button>
                </div>
              </div>
            </div>
          </div>
        </div>
      `;
      }).join("");

      const postedCount = clipList.filter((c) => c.youtube?.status === "done" || Boolean(c.youtube_url)).length;
      const topScore = clipList.length ? Math.max(...clipList.map((c) => Number(c.score || 0))) : 0;
      const firstThumb = clipList.find((c) => c.thumbnail_url)?.thumbnail_url || "";

      const pct = Math.max(0, Math.min(100, Number(job.progress || 0)));
      const stepNum = Number(job.step || (pct < 50 ? 1 : pct < 55 ? 2 : 3));
      const isLocal = !job.url || job.url === "local";
      const segs = [
        { n: 1, label: "Ingest", pct: stepNum > 1 ? 100 : Math.min(100, Math.round((pct / 50) * 100)) },
        { n: 2, label: "Analyze", pct: stepNum > 2 ? 100 : stepNum === 2 ? Math.max(12, Math.min(100, Math.round(((pct - 50) / 5) * 100))) : 0 },
        { n: 3, label: "Render", pct: stepNum === 3 ? Math.max(6, Math.min(100, Math.round(((pct - 55) / 45) * 100))) : 0 },
      ];
      const defaultSub = stepNum === 1 ? (isLocal ? "Loading local video" : "Fetching video") : (stepNum === 2 ? "Finding highlights with AI" : "Reframing & burning captions");
      const detailSub = job.detail || defaultSub;
      const stepsHtml = isActive ? `
        <div class="job-progress-card">
          <div class="seg-steps">
            ${segs.map((s) => {
              const cls = s.n < stepNum ? "done" : (s.n === stepNum ? "active" : "");
              const icon = s.n < stepNum ? "✓" : String(s.n);
              return `
                <div class="seg-step ${cls}">
                  <div class="seg-step-head"><span class="seg-num">${icon}</span><span>${s.label}</span></div>
                  <div class="seg-track"><div class="seg-fill" style="width:${s.pct}%"></div></div>
                </div>
              `;
            }).join("")}
          </div>
          <div class="job-progress-detail">
            <div class="job-detail-left">
              <span class="spinner sm"></span>
              <div>
                <div class="job-detail-title">${escapeHtml(job.message || "Working…")}</div>
                <div class="job-detail-sub">${escapeHtml(detailSub)}</div>
              </div>
            </div>
            <span class="job-progress-pct">${pct}%</span>
          </div>
        </div>
      ` : "";

      const statusBadge = isActive
        ? `<span class="badge working">Working</span>`
        : job.status === "ready"
          ? `<div class="stat-strip">
              <div class="stat-box"><small>Clips</small><strong>${clipList.length}</strong></div>
              <div class="stat-box"><small>Posted</small><strong>${postedCount}</strong></div>
              <div class="stat-box"><small>Top</small><strong class="hi">${topScore}</strong></div>
            </div>`
          : `<span class="badge ${job.status}">${escapeHtml(job.status)}</span>`;

      const isExpanded = Object.prototype.hasOwnProperty.call(state.expandedJobs, job.id)
        ? Boolean(state.expandedJobs[job.id])
        : (isActive || jobIdx === 0 || job.status !== "ready");

      return `
        <article class="job-card">
          <div class="job-head">
            <div class="job-meta-left">
              <div class="job-thumb">${isActive ? `<span class="spinner"></span>` : (firstThumb ? `<img src="${escapeHtml(firstThumb)}" alt="" />` : "▶")}</div>
              <div style="min-width:0;">
                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                  <span class="job-title">${escapeHtml(job.title || job.url)}</span>
                  ${isActive ? statusBadge : ""}
                </div>
                <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
                  <span class="source-chip">${escapeHtml(isLocal ? "Local" : "YouTube")}</span>
                  ${job.selection ? `<span class="source-chip">${escapeHtml(job.selection)}</span>` : ""}
                  <button class="folder-chip ${job.folder ? "" : "empty"}" data-move-folder="${job.id}" type="button" title="${job.folder ? "Change game / folder" : "Assign game / folder"}">${job.folder ? `▸ ${escapeHtml(job.folder)}` : "+ Folder"}</button>
                </div>
              </div>
            </div>
            <div style="display:flex;align-items:center;gap:6px;flex-shrink:0;">
              ${!isActive ? statusBadge : ""}
              ${!isActive && job.can_rerun ? `<button class="ghost-btn xs" data-rerun="${job.id}" type="button" title="Re-run using cached video (no re-download)">Re-run</button>` : ""}
              ${job.status === "ready" && clipList.length ? `<button class="ghost-btn xs" data-zip="${job.id}" type="button">ZIP</button>` : ""}
              ${isActive
                ? `<button class="ghost-btn del-btn" data-cancel="${job.id}" type="button">Stop</button>`
                : `<button class="ghost-btn xs icon-sq del-btn" data-del-job="${job.id}" type="button" title="Delete job &amp; clips" aria-label="Delete job">×</button>`}
              <button class="ghost-btn xs icon-sq chev-btn ${isExpanded ? "open" : ""}" data-toggle-job="${job.id}" data-open="${isExpanded ? "1" : "0"}" type="button" title="Expand / collapse job" aria-label="Expand or collapse job">▾</button>
            </div>
          </div>
          ${isExpanded ? stepsHtml : ""}
          ${job.warning && isExpanded ? `<div class="warn-box">${escapeHtml(job.warning)}</div>` : ""}
          ${job.error && isExpanded ? `<div class="error-box">${escapeHtml(job.error)}${job.error_code === "youtube_auth" ? ` <button class="ghost-btn xs" data-open-cookies="1" type="button" style="margin-left:8px;">Update cookies</button>` : ""}${job.can_rerun ? ` <button class="ghost-btn xs" data-rerun="${job.id}" type="button" style="margin-left:6px;">Re-run (cached)</button>` : (job.url && job.url !== "local" ? ` <button class="ghost-btn xs" data-retry="${job.id}" type="button" style="margin-left:6px;">Retry</button>` : "")}</div>` : ""}
          ${clipsHtml && isExpanded ? `<div class="clips-grid">${clipsHtml}</div>` : ""}
        </article>
      `;
    }).join("");

    list.querySelectorAll("[data-cancel]").forEach((b) =>
      b.addEventListener("click", async () => {
        b.disabled = true; b.textContent = "Stopping…";
        try {
          await apiJson(`/api/jobs/${b.dataset.cancel}/cancel`, { method: "POST" });
          toast("Job stopped", "warn");
        } catch (err) { toast(err.message, "err"); }
        await refreshJobs();
      })
    );
    list.querySelectorAll("[data-del-job]").forEach((b) =>
      b.addEventListener("click", async () => {
        if (!window.confirm("Delete this job and all of its rendered clips?")) return;
        const jid = b.dataset.delJob;
        delete state.expandedJobs[jid];
        state.jobs = state.jobs.filter((j) => j.id !== jid);
        renderJobs();
        try {
          await apiJson(`/api/jobs/${jid}`, { method: "DELETE" });
          toast("Job deleted", "ok");
        } catch (err) { toast(err.message, "err"); }
        await refreshJobs();
      })
    );
    list.querySelectorAll("[data-copy]").forEach((b) =>
      b.addEventListener("click", async () => {
        const [jid, idxStr] = b.dataset.copy.split(":");
        const clip = state.jobs.find((j) => j.id === jid)?.clips?.find((c) => c.index === Number(idxStr));
        if (!clip) return;
        const tags = (clip.hashtags || []).map((h) => `#${String(h).replace(/^#+/, "")}`).join(" ");
        const text = [clip.title, clip.description || clip.reason, tags].filter(Boolean).join("\n\n");
        try { await navigator.clipboard.writeText(text); toast("Copied title, description & hashtags", "ok"); }
        catch (_) { toast("Copy failed", "err"); }
      })
    );
    list.querySelectorAll("[data-toggle-job]").forEach((b) =>
      b.addEventListener("click", () => {
        const jid = b.dataset.toggleJob;
        state.expandedJobs[jid] = b.dataset.open !== "1";
        renderJobs();
      })
    );
    list.querySelectorAll("[data-del-clip]").forEach((b) =>
      b.addEventListener("click", async () => {
        if (!window.confirm("Delete this clip?")) return;
        const [jid, idx] = b.dataset.delClip.split(":");
        try {
          await apiJson(`/api/jobs/${jid}/clips/${idx}`, { method: "DELETE" });
          toast("Clip deleted", "ok");
        } catch (err) { toast(err.message, "err"); }
        refreshJobs();
      })
    );
    list.querySelectorAll("[data-dl]").forEach((b) => b.addEventListener("click", () => downloadFile(b.dataset.dl, b.dataset.name)));
    list.querySelectorAll("[data-rerun]").forEach((b) => b.addEventListener("click", () => openRerunModal(b.dataset.rerun)));
    list.querySelectorAll("[data-move-folder]").forEach((b) => b.addEventListener("click", () => openFolderModal(b.dataset.moveFolder)));
    list.querySelectorAll("[data-more-toggle]").forEach((b) =>
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        const menu = b.nextElementSibling;
        const wasOpen = menu.classList.contains("open");
        closeAllClipMenus();
        if (!wasOpen) menu.classList.add("open");
      })
    );
    list.querySelectorAll("[data-watch]").forEach((b) => b.addEventListener("click", () => {
      closeAllClipMenus();
      const [jid, idx] = b.dataset.watch.split(":");
      openWatchModal(jid, idx);
    }));
    list.querySelectorAll("[data-zip]").forEach((b) => b.addEventListener("click", () => downloadFile(`/api/jobs/${b.dataset.zip}/zip`, `cliphell-${b.dataset.zip}.zip`)));
    list.querySelectorAll("[data-thumb]").forEach((b) =>
      b.addEventListener("click", () => {
        const [jid, idxStr] = b.dataset.thumb.split(":");
        const idx = Number(idxStr);
        const clip = state.jobs.find((j) => j.id === jid)?.clips?.find((c) => c.index === idx);
        if (!clip) return;
        state.thumbTarget = { jid, idx };
        state.thumbUseAuto = true;
        $("thHeadline").value = clip.title || "";
        const slider = $("thAtTime");
        slider.min = String(clip.start || 0);
        slider.max = String(Math.max((clip.start || 0) + 1, clip.end || 10));
        slider.value = String(clip.start || 0);
        $("thTimeLabel").textContent = "Auto";
        const img = $("thPreviewImg");
        if (clip.thumbnail_url) {
          img.src = clip.thumbnail_url;
          img.classList.remove("hidden");
          $("thPreviewEmpty").classList.add("hidden");
        } else {
          img.classList.add("hidden");
          $("thPreviewEmpty").classList.remove("hidden");
        }
        openModal("thumbModal");
      })
    );
    list.querySelectorAll("[data-edit]").forEach((b) =>
      b.addEventListener("click", () => {
        const [jid, idxStr] = b.dataset.edit.split(":");
        const idx = Number(idxStr);
        const clip = state.jobs.find((j) => j.id === jid)?.clips?.find((c) => c.index === idx);
        if (!clip) return;
        state.editTarget = { jid, idx };
        $("edTitle").value = clip.title || "";
        $("edStart").value = clip.start;
        $("edEnd").value = clip.end;
        $("edHook").value = clip.hook || "";
        $("edTranscript").textContent = "Loading transcript…";
        openModal("editModal");
        apiJson(`/api/jobs/${jid}/transcript?start=${clip.start}&end=${clip.end}`)
          .then((tr) => { $("edTranscript").textContent = (tr.words || []).map((w) => w.text).join(" ") || "No transcript words in this range."; })
          .catch(() => { $("edTranscript").textContent = "Transcript unavailable."; });
      })
    );
    list.querySelectorAll("[data-pub]").forEach((b) =>
      b.addEventListener("click", async () => {
        const [jid, idxStr] = b.dataset.pub.split(":");
        const idx = Number(idxStr);
        const clip = state.jobs.find((j) => j.id === jid)?.clips?.find((c) => c.index === idx);
        if (!clip) return;
        state.publishTarget = { jid, idx };
        $("pubTitle").value = clip.title || "";
        $("pubDesc").value = clip.description || "";
        $("pubTags").value = (clip.hashtags || []).join(", ");
        try {
          const yt = await apiJson("/api/youtube");
          $("publishStatusBox").textContent = yt.connected ? `✓ ${yt.message}` : yt.message;
          $("ytGuideBox").classList.toggle("hidden", Boolean(yt.configured || yt.connected));
          $("btnConnectYt").classList.toggle("hidden", !yt.configured || yt.connected);
        } catch (err) { $("publishStatusBox").textContent = err.message; }
        openModal("publishModal");
      })
    );
    list.querySelectorAll("[data-open-cookies]").forEach((b) => b.addEventListener("click", () => { loadCookiesStatus(); openModal("cookiesModal"); }));
    list.querySelectorAll("[data-retry]").forEach((b) =>
      b.addEventListener("click", async () => {
        const job = state.jobs.find((j) => j.id === b.dataset.retry);
        if (!job?.options) return;
        await apiJson("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(job.options) });
        refreshJobs();
      })
    );
  }

  async function refreshJobs(force = false) {
    try {
      const next = await apiJson("/api/jobs");
      const sig = JSON.stringify([state.filter, state.expandedJobs, next]);
      state.jobs = next;
      if (!force && sig === state.lastJobsSig) return;
      // Avoid interrupting an inline clip video currently playing during a background poll
      const playing = !force && Array.from(document.querySelectorAll(".clip-card video")).some((v) => !v.paused && !v.ended);
      if (playing && state.lastJobsSig) return;
      state.lastJobsSig = sig;
      renderJobs();
    } catch (_) {}
  }

  // ---------- Actionable Setup & Settings ----------
  function pollPrepare() {
    clearInterval(state.setupTimer);
    state.setupTimer = setInterval(async () => {
      const next = await loadSetupStatus(false);
      if (!next.task?.running) {
        clearInterval(state.setupTimer);
        state.setupTimer = null;
        loadSettings();
      }
    }, 900);
  }

  async function triggerPrepare(payload) {
    await apiJson("/api/setup/prepare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    pollPrepare();
    await loadSetupStatus(false);
  }

  async function startOllamaNow(btn) {
    if (btn) { btn.disabled = true; btn.textContent = "Starting…"; }
    try {
      const res = await apiJson("/api/setup/start-ollama", { method: "POST" });
      toast(res.detail, res.ok ? "ok" : "err");
    } catch (err) {
      toast(err.message, "err");
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = "Start Ollama"; }
      await loadSetupStatus(false);
      await loadSettings();
    }
  }

  async function loadSettings() {
    const s = await apiJson("/api/settings");
    const vText = `v${s.app_version}`;
    if ($("appVersionBadge")) $("appVersionBadge").textContent = vText;
    if ($("topVersionBadge")) $("topVersionBadge").textContent = vText;
    $("stProvider").value = s.ai_provider || "";
    $("stWhisperModel").value = s.whisper_model;
    $("stWhisperDevice").value = s.whisper_device;
    $("stBeam").value = String(s.whisper_beam_size);
    $("stOllamaModel").value = s.ollama_model;
    $("dataDirLabel").textContent = s.data_dir;

    $("geminiKeyPill").textContent = s.gemini_set ? "Set" : "Not set";
    $("geminiKeyPill").className = `state-pill ${s.gemini_set ? "ok" : ""}`;
    $("claudeKeyPill").textContent = s.claude_set ? "Set" : "Not set";
    $("claudeKeyPill").className = `state-pill ${s.claude_set ? "ok" : ""}`;

    const gpuPill = $("gpuPill");
    if (s.cuda_available) {
      gpuPill.textContent = "CUDA 12 Ready";
      gpuPill.className = "state-pill ok";
      $("gpuStatusLine").textContent = `Active runtime: ${s.whisper_runtime}`;
      $("btnInstallCudaSettings").classList.add("hidden");
    } else if (s.cuda_needs_runtime) {
      gpuPill.textContent = "CUDA needed";
      gpuPill.className = "state-pill warn";
      $("gpuStatusLine").textContent = `NVIDIA GPU detected: install CUDA 12 runtime to unlock GPU speed`;
      $("btnInstallCudaSettings").classList.remove("hidden");
    } else {
      gpuPill.textContent = "CPU mode";
      gpuPill.className = "state-pill";
      $("gpuStatusLine").textContent = `Active runtime: ${s.whisper_runtime}`;
      $("btnInstallCudaSettings").classList.add("hidden");
    }
    return s;
  }

  async function loadSetupStatus(autoPrompt = false) {
    const env = await apiJson("/api/setup/status");
    state.lastEnv = env;

    // Reflect Ollama inside Settings modal too
    const olPill = $("stOllamaPill");
    const olBtn = $("btnStartOllamaSettings");
    if (env.ai.ollama_running) {
      olPill.textContent = "Running";
      olPill.className = "state-pill ok";
      $("stOllamaDetail").textContent = env.ai.model_ready ? `Model ${env.ai.model} ready` : `Running, model ${env.ai.model} not pulled yet`;
      olBtn.classList.add("hidden");
    } else if (env.ai.ollama_installed) {
      olPill.textContent = "Stopped";
      olPill.className = "state-pill warn";
      $("stOllamaDetail").textContent = "Ollama is installed but not running";
      olBtn.classList.remove("hidden");
    } else {
      olPill.textContent = "Not installed";
      olPill.className = "state-pill err";
      $("stOllamaDetail").textContent = "Install Ollama to run local AI moment detection";
      olBtn.classList.add("hidden");
    }

    const missing = [];
    if (!env.ffmpeg.ok) missing.push("ffmpeg (libass)");
    if (!env.whisper.ok) missing.push(`Whisper (${env.whisper.model})`);
    if (!env.ai.ok) missing.push(env.ai.provider === "ollama" ? (env.ai.ollama_running ? `Model (${env.ai.model})` : "Ollama server") : env.ai.provider);
    if (env.cuda.needs_runtime) missing.push("CUDA 12 runtime");

    const pill = $("engineBadge");
    const dot = $("engineDot");
    const txt = $("engineText");
    if (missing.length) {
      pill.classList.add("warn"); dot.className = "dot warn";
      txt.textContent = "Setup needed";
      $("setupBanner").classList.remove("hidden");
      $("setupBannerDetail").textContent = `Action needed: ${missing.join(", ")}`;
    } else {
      pill.classList.remove("warn"); dot.className = "dot ok";
      txt.textContent = `${env.ai.model} (${env.ai.provider})`;
      $("setupBanner").classList.add("hidden");
    }

    // Build actionable checklist with Start / Download buttons
    const aiAction = env.ai.provider !== "ollama"
      ? ""
      : !env.ai.ollama_installed
        ? `<button class="ghost-btn xs" data-act="install-ollama" type="button">Install Ollama</button>`
        : !env.ai.ollama_running
          ? `<button class="ghost-btn xs" data-act="start-ollama" type="button">Start Ollama</button>`
          : !env.ai.model_ready
            ? `<button class="ghost-btn xs" data-act="pull-llm" type="button">Pull model</button>`
            : "";

    const items = [
      { name: "ffmpeg (libass)", ok: env.ffmpeg.ok, detail: env.ffmpeg.detail, action: "" },
      { name: "JS runtime (YouTube)", ok: env.js_runtime.ok, detail: env.js_runtime.detail, action: "" },
      {
        name: `Whisper (${env.whisper.model})`,
        ok: env.whisper.ok,
        detail: env.whisper.detail,
        action: env.whisper.ok ? "" : `<button class="ghost-btn xs" data-act="dl-whisper" type="button">Download</button>`,
      },
      {
        name: `AI (${env.ai.provider})`,
        ok: env.ai.ok,
        detail: env.ai.detail,
        action: aiAction,
      },
      {
        name: "GPU / CUDA",
        ok: !env.cuda.needs_runtime,
        detail: env.cuda.detail,
        action: env.cuda.needs_runtime ? `<button class="ghost-btn xs" data-act="install-cuda" type="button">Install CUDA 12</button>` : "",
      },
    ];

    $("setupChecks").innerHTML = items.map((it) => `
      <div class="check-item">
        <div class="check-left">
          <strong>${escapeHtml(it.name)}</strong>
          <span class="muted">${escapeHtml(it.detail)}</span>
        </div>
        <div class="check-right">
          <span class="state-pill ${it.ok ? "ok" : "warn"}">${it.ok ? "Ready" : "Action"}</span>
          ${it.action}
        </div>
      </div>
    `).join("");

    $("setupChecks").querySelectorAll("[data-act]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const act = btn.dataset.act;
        if (act === "start-ollama") startOllamaNow(btn);
        else if (act === "install-ollama") triggerPrepare({ install_ollama: true, pull_llm: true, download_whisper: false, install_cuda: false });
        else if (act === "pull-llm") triggerPrepare({ install_ollama: false, pull_llm: true, download_whisper: false, install_cuda: false });
        else if (act === "dl-whisper") triggerPrepare({ install_ollama: false, pull_llm: false, download_whisper: true, install_cuda: false });
        else if (act === "install-cuda") triggerPrepare({ install_ollama: false, pull_llm: false, download_whisper: false, install_cuda: true });
      });
    });

    const task = env.task || {};
    $("setupProgressWrap").classList.toggle("hidden", !task.running && task.step !== "done");
    if (task.running || task.step === "done") {
      $("setupProgressBar").style.width = `${task.progress || 0}%`;
      $("setupProgressText").textContent = `${task.message || ""} (${task.progress || 0}%)`;
    }
    $("setupError").classList.toggle("hidden", !task.error);
    if (task.error) $("setupError").textContent = task.error;
    $("btnPrepareEnv").disabled = Boolean(task.running);

    if (autoPrompt && missing.length && !state.promptedSetup) {
      state.promptedSetup = true;
      openModal("setupModal");
    }
    return env;
  }

  async function loadCookiesStatus() {
    const c = await apiJson("/api/cookies");
    $("cookiesStatusBox").textContent = c.valid ? `✓ ${c.message}` : c.message;
    $("cookieDot").className = c.valid ? "dot ok" : "dot";
  }

  // ---------- Event Handlers ----------
  $("btnGenerate").addEventListener("click", async () => {
    const env = await loadSetupStatus(false);
    if (!env.ffmpeg.ok || !env.whisper.ok) { openModal("setupModal"); return; }
    const common = {
      clip_count: state.clipCount, min_len: state.minLen, max_len: state.maxLen,
      style: state.style, layout: state.layout, aspect: state.aspect,
      trim_pauses: $("optTrim").checked, highlight_keywords: $("optKeywords").checked,
      emoji: $("optEmoji").checked, hook: $("optHook").checked, thumbnail: $("optThumb").checked,
      prompt: $("optPrompt").value.trim(),
      folder: $("optFolder").value.trim(),
      start_time: $("optStartTime").value !== "" ? Number($("optStartTime").value) : null,
      end_time: $("optEndTime").value !== "" ? Number($("optEndTime").value) : null,
    };
    const genBtn = $("btnGenerate");
    const prevLabel = genBtn.textContent;
    try {
      if (state.sourceMode === "url") {
        const url = $("inputUrl").value.trim();
        if (!url) { toast("Enter a YouTube URL first.", "warn"); return; }
        genBtn.disabled = true;
        genBtn.textContent = "Starting…";
        await apiJson("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url, ...common }) });
        $("inputUrl").value = "";
        toast("Job started. Watching live progress.", "ok");
      } else {
        const file = $("inputFile").files?.[0];
        if (!file) { toast("Select a local video file first.", "warn"); return; }
        genBtn.disabled = true;
        genBtn.textContent = "Uploading 0%…";
        const fd = new FormData();
        fd.append("file", file);
        Object.entries(common).forEach(([k, v]) => { if (v !== null) fd.append(k, String(v)); });
        await uploadWithProgress("/api/jobs/upload", fd, (loaded, total) => {
          const pct = Math.min(99, Math.round((loaded / Math.max(1, total)) * 100));
          const mbDone = (loaded / 1e6).toFixed(0);
          const mbTot = (total / 1e6).toFixed(0);
          genBtn.textContent = `Uploading ${pct}% (${mbDone}/${mbTot} MB)…`;
        });
        $("inputFile").value = "";
        toast("Upload complete. Processing started.", "ok");
      }
      refreshJobs();
    } catch (err) {
      toast(err.message || "Could not start job", "err");
    } finally {
      genBtn.disabled = false;
      genBtn.textContent = prevLabel;
    }
  });

  $("engineBadge").addEventListener("click", async () => { await loadSetupStatus(false); openModal("setupModal"); });
  $("btnBannerSetup").addEventListener("click", async () => { await loadSetupStatus(false); openModal("setupModal"); });
  $("btnRecheckEnv").addEventListener("click", () => loadSetupStatus(false));
  $("btnStartOllamaSettings").addEventListener("click", (e) => startOllamaNow(e.currentTarget));
  $("btnInstallCudaSettings").addEventListener("click", () => {
    closeModal("settingsModal"); openModal("setupModal");
    triggerPrepare({ install_ollama: false, pull_llm: false, download_whisper: false, install_cuda: true });
  });

  $("btnSettings").addEventListener("click", async () => { await loadSettings(); await loadSetupStatus(false); openModal("settingsModal"); });
  $("btnSaveSettings").addEventListener("click", async () => {
    await apiJson("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ai_provider: $("stProvider").value,
        whisper_model: $("stWhisperModel").value,
        whisper_device: $("stWhisperDevice").value,
        whisper_beam_size: Number($("stBeam").value),
        ollama_model: $("stOllamaModel").value.trim(),
        gemini_api_key: $("stGeminiKey").value.trim() || null,
        anthropic_api_key: $("stClaudeKey").value.trim() || null,
      }),
    });
    $("stGeminiKey").value = ""; $("stClaudeKey").value = "";
    await loadSettings(); await loadSetupStatus(false);
    closeModal("settingsModal");
  });
  $("btnClearGemini").addEventListener("click", async () => {
    await apiJson("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ clear_gemini: true }) });
    $("stGeminiKey").value = ""; await loadSettings();
  });
  $("btnClearClaude").addEventListener("click", async () => {
    await apiJson("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ clear_claude: true }) });
    $("stClaudeKey").value = ""; await loadSettings();
  });
  $("btnOpenDataDir").addEventListener("click", () => window.pywebview?.api?.open_data_dir?.());
  $("btnOpenSetup").addEventListener("click", async () => { closeModal("settingsModal"); await loadSetupStatus(false); openModal("setupModal"); });
  $("btnPrepareEnv").addEventListener("click", async () => {
    const env = await loadSetupStatus(false);
    await triggerPrepare({
      install_ollama: env.ai.provider === "ollama" && !env.ai.ollama_installed,
      download_whisper: !env.whisper.ok,
      pull_llm: env.ai.provider === "ollama" && !env.ai.model_ready,
      install_cuda: Boolean(env.cuda.needs_runtime),
    });
  });

  $("btnCookies").addEventListener("click", async () => { await loadCookiesStatus(); openModal("cookiesModal"); });
  $("btnUploadCookies").addEventListener("click", async () => {
    const file = $("cookiesFile").files?.[0];
    if (!file) return;
    let content = await file.text();
    if (new Blob([content]).size > 1024 * 1024) content = filterNetscapeCookies(content);
    const fd = new FormData();
    fd.append("file", new Blob([content], { type: "text/plain" }), "cookies.txt");
    try { await apiJson("/api/cookies", { method: "POST", body: fd }); await loadCookiesStatus(); toast("YouTube cookies saved", "ok"); } catch (err) { toast(err.message, "err"); }
  });
  $("btnImportBrowserCookies").addEventListener("click", async () => {
    try {
      await apiJson("/api/cookies/browser", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ browser: $("cookieBrowser").value }) });
      await loadCookiesStatus();
      toast("Imported cookies from browser", "ok");
    } catch (err) { toast(err.message, "err"); }
  });
  $("btnClearCookies").addEventListener("click", async () => { await apiJson("/api/cookies", { method: "DELETE" }); await loadCookiesStatus(); toast("Cookies cleared", "info"); });
  $("btnYtSignin").addEventListener("click", async () => { if (!window.pywebview?.api?.youtube_signin) return; await window.pywebview.api.youtube_signin(); await loadCookiesStatus(); toast("YouTube cookies updated", "ok"); });

  $("thAtTime").addEventListener("input", (e) => {
    state.thumbUseAuto = false;
    $("thTimeLabel").textContent = `${Number(e.target.value).toFixed(1)}s`;
  });
  $("thAutoTime").addEventListener("click", () => {
    state.thumbUseAuto = true;
    $("thTimeLabel").textContent = "Auto";
  });
  $("btnRenderThumb").addEventListener("click", async () => {
    if (!state.thumbTarget) return;
    const { jid, idx } = state.thumbTarget;
    const btn = $("btnRenderThumb");
    btn.disabled = true; btn.textContent = "Rendering…";
    try {
      const res = await apiJson(`/api/jobs/${jid}/clips/${idx}/thumbnail`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          headline: $("thHeadline").value.trim(),
          style: $("thStyle").value,
          position: $("thPosition").value,
          at_time: state.thumbUseAuto ? null : Number($("thAtTime").value),
        }),
      });
      if (res.thumbnail_url) {
        $("thPreviewImg").src = res.thumbnail_url;
        $("thPreviewImg").classList.remove("hidden");
        $("thPreviewEmpty").classList.add("hidden");
      }
      toast("Thumbnail updated", "ok");
      refreshJobs();
    } catch (err) { toast(err.message, "err"); }
    finally { btn.disabled = false; btn.textContent = "Regenerate"; }
  });
  $("btnSaveClipEdit").addEventListener("click", async () => {
    if (!state.editTarget) return;
    const { jid, idx } = state.editTarget;
    try {
      $("btnSaveClipEdit").disabled = true;
      await apiJson(`/api/jobs/${jid}/clips/${idx}/edit`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: $("edTitle").value.trim(), start: Number($("edStart").value), end: Number($("edEnd").value), text: $("edHook").value.trim() }),
      });
      closeModal("editModal"); refreshJobs(); toast("Clip re-rendered", "ok");
    } catch (err) { toast(err.message, "err"); } finally { $("btnSaveClipEdit").disabled = false; }
  });
  $("btnConnectYt").addEventListener("click", () => {
    const url = `${window.location.origin}/api/youtube/connect`;
    if (window.pywebview?.api?.open_external) window.pywebview.api.open_external(url);
    else window.open(url, "_blank");
  });
  $("btnPublishClip").addEventListener("click", async () => {
    if (!state.publishTarget) return;
    const { jid, idx } = state.publishTarget;
    const tags = $("pubTags").value.split(",").map((t) => t.trim()).filter(Boolean);
    try {
      await apiJson(`/api/jobs/${jid}/clips/${idx}/youtube`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: $("pubTitle").value.trim(), description: $("pubDesc").value.trim(), hashtags: tags, privacy: $("pubPrivacy").value }),
      });
      closeModal("publishModal"); toast("Uploaded to YouTube Shorts!", "ok");
    } catch (err) { toast(err.message, "err"); }
  });

  // Switch between macOS traffic lights and Windows SVG controls
  async function initPywebviewBridge() {
    if (!window.pywebview?.api?.platform_tag) return;
    try {
      const tag = await window.pywebview.api.platform_tag();
      if (tag === "win" || tag === "linux") {
        $("macControls").classList.add("hidden");
        $("winControls").classList.remove("hidden");
      } else {
        $("macControls").classList.remove("hidden");
        $("winControls").classList.add("hidden");
      }
      $("btnYtSignin").classList.remove("hidden");
    } catch {
      // Ignore bridge init errors before window attaches
    }
  }
  window.addEventListener("pywebviewready", initPywebviewBridge);
  initPywebviewBridge();

  // Show OAuth callback status toast if redirected back from Google
  const qs = new URLSearchParams(window.location.search);
  if (qs.get("yt") === "connected") {
    toast("YouTube channel connected!", "ok");
    window.history.replaceState({}, "", "/");
  } else if (qs.get("yt_error")) {
    toast(`YouTube connect failed: ${qs.get("yt_error")}`, "err");
    window.history.replaceState({}, "", "/");
  }

  // Re-run Job modal controls
  $("btnRrLoadOrig").addEventListener("click", () => {
    const job = state.jobs.find((j) => j.id === state.rerunTarget);
    if (job) { fillRerunForm(job.options || {}, job.folder || ""); toast("Loaded job's original settings", "info"); }
  });
  $("btnRrLoadSidebar").addEventListener("click", () => {
    fillRerunForm({
      clip_count: state.clipCount, min_len: state.minLen, max_len: state.maxLen,
      aspect: state.aspect, layout: state.layout, style: state.style,
      hook: $("optHook").checked, highlight_keywords: $("optKeywords").checked,
      emoji: $("optEmoji").checked, trim_pauses: $("optTrim").checked,
      thumbnail: $("optThumb").checked, prompt: $("optPrompt").value.trim(),
      start_time: $("optStartTime").value !== "" ? Number($("optStartTime").value) : null,
      end_time: $("optEndTime").value !== "" ? Number($("optEndTime").value) : null,
    }, $("optFolder").value.trim());
    toast("Loaded current sidebar settings", "info");
  });
  $("btnConfirmRerun").addEventListener("click", async () => {
    if (!state.rerunTarget) return;
    const btn = $("btnConfirmRerun");
    const [minS, maxS] = $("rrLength").value.split("-").map(Number);
    const payload = {
      options: {
        clip_count: Number($("rrClipCount").value),
        min_len: minS || 30,
        max_len: maxS || 60,
        aspect: $("rrAspect").value,
        layout: $("rrLayout").value,
        style: $("rrStyle").value,
        prompt: $("rrPrompt").value.trim(),
        start_time: $("rrStart").value !== "" ? Number($("rrStart").value) : null,
        end_time: $("rrEnd").value !== "" ? Number($("rrEnd").value) : null,
        hook: $("rrHook").checked,
        highlight_keywords: $("rrHighlight").checked,
        emoji: $("rrEmoji").checked,
        trim_pauses: $("rrTrim").checked,
        thumbnail: $("rrThumb").checked,
      },
      folder: $("rrFolder").value.trim(),
      fresh_transcript: $("rrFreshTx").checked,
      keep_old_clips: $("rrKeepOld").checked,
    };
    btn.disabled = true;
    btn.textContent = "Starting…";
    try {
      const updated = await apiJson(`/api/jobs/${state.rerunTarget}/rerun`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.expandedJobs[updated.id] = true;
      closeModal("rerunModal");
      toast(payload.keep_old_clips ? "Started new job copy using cached video" : "Re-running job using cached video", "ok");
      await refreshJobs(true);
    } catch (err) {
      toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "Re-run Job";
    }
  });

  // Library search & folder modal
  $("librarySearch").addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    renderJobs();
  });
  $("btnFmSave").addEventListener("click", () => {
    if (state.folderTarget) saveJobFolder(state.folderTarget, $("fmInput").value);
  });
  $("btnFmClear").addEventListener("click", () => {
    if (state.folderTarget) saveJobFolder(state.folderTarget, "");
  });
  $("fmInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && state.folderTarget) {
      e.preventDefault();
      saveJobFolder(state.folderTarget, $("fmInput").value);
    }
  });

  // Live Watch modal controls + keyboard navigation
  $("btnWatchPrev").addEventListener("click", () => stepWatchModal(-1));
  $("btnWatchNext").addEventListener("click", () => stepWatchModal(1));
  $("wLoopToggle").addEventListener("change", (e) => { $("watchVideo").loop = e.target.checked; });
  $("btnWatchDownload").addEventListener("click", () => {
    if (!state.watchTarget) return;
    const clip = state.jobs.find((j) => j.id === state.watchTarget.jid)?.clips?.find((c) => c.index === state.watchTarget.idx);
    if (clip) downloadFile(clip.video_url, clip.filename);
  });
  $("btnWatchEdit").addEventListener("click", () => {
    if (!state.watchTarget) return;
    const { jid, idx } = state.watchTarget;
    closeModal("watchModal");
    document.querySelector(`[data-edit="${jid}:${idx}"]`)?.click();
  });
  $("btnWatchThumb").addEventListener("click", () => {
    if (!state.watchTarget) return;
    const { jid, idx } = state.watchTarget;
    closeModal("watchModal");
    document.querySelector(`[data-thumb="${jid}:${idx}"]`)?.click();
  });
  $("watchModal").addEventListener("click", (e) => {
    if (e.target.id === "watchModal") closeModal("watchModal");
  });
  document.addEventListener("keydown", (e) => {
    if (!state.watchTarget) return;
    if (e.key === "Escape") closeModal("watchModal");
    else if (e.key === "ArrowLeft") stepWatchModal(-1);
    else if (e.key === "ArrowRight") stepWatchModal(1);
    else if (e.key === " " && !["INPUT", "TEXTAREA", "BUTTON", "SELECT"].includes(document.activeElement?.tagName)) {
      e.preventDefault();
      const v = $("watchVideo");
      if (v.paused) v.play().catch(() => {}); else v.pause();
    }
  });

  // Always silence video playback if the window hides or unloads
  window.addEventListener("pagehide", () => {
    stopVideoHard($("watchVideo"));
    document.querySelectorAll("video").forEach((el) => { try { el.pause(); } catch (_) {} });
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && !state.watchTarget) {
      stopVideoHard($("watchVideo"));
    }
  });

  // Boot
  startCaptionStage();
  loadSettings().catch(() => {});
  loadCookiesStatus().catch(() => {});
  loadSetupStatus(true).catch(() => {});
  refreshJobs();
  setInterval(refreshJobs, 2500);
})();
