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
    jobs: [],
    envReady: true,
    lastEnv: null,
    promptedSetup: false,
    thumbTarget: null,
    editTarget: null,
    publishTarget: null,
    setupTimer: null,
  };

  function openModal(id) { $(id).classList.remove("hidden"); }
  function closeModal(id) { $(id).classList.add("hidden"); }

  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => closeModal(btn.dataset.close));
  });

  function setActive(selector, attr, val) {
    document.querySelectorAll(selector).forEach((el) => {
      el.classList.toggle("active", el.dataset[attr] === String(val));
    });
  }

  // Source tabs
  document.querySelectorAll("[data-source]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.sourceMode = btn.dataset.source;
      setActive("[data-source]", "source", state.sourceMode);
      $("panelUrl").classList.toggle("hidden", state.sourceMode !== "url");
      $("panelFile").classList.toggle("hidden", state.sourceMode !== "file");
    });
  });

  // Output pills
  document.querySelectorAll("[data-clips]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.clipCount = Number(btn.dataset.clips);
      setActive("[data-clips]", "clips", state.clipCount);
    });
  });
  document.querySelectorAll("[data-len]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [lo, hi] = btn.dataset.len.split(",").map(Number);
      state.minLen = lo;
      state.maxLen = hi;
      setActive("[data-len]", "len", btn.dataset.len);
    });
  });

  // Aspect, layout, caption style, filter tabs
  document.querySelectorAll("[data-aspect]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.aspect = btn.dataset.aspect;
      setActive("[data-aspect]", "aspect", state.aspect);
    });
  });
  document.querySelectorAll("[data-layout]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.layout = btn.dataset.layout;
      setActive("[data-layout]", "layout", state.layout);
    });
  });
  document.querySelectorAll("[data-style]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.style = btn.dataset.style;
      setActive("[data-style]", "style", state.style);
    });
  });
  document.querySelectorAll("[data-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.filter = btn.dataset.filter;
      setActive("[data-filter]", "filter", state.filter);
      renderJobs();
    });
  });

  // Presets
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
      state.layout = p.layout;
      state.aspect = p.aspect;
      $("optTrim").checked = p.trim;
      setActive("[data-layout]", "layout", p.layout);
      setActive("[data-aspect]", "aspect", p.aspect);
    });
  });

  async function apiJson(url, opts) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
    return data;
  }

  function downloadFile(url, filename) {
    if (window.pywebview?.api?.save_url) {
      window.pywebview.api.save_url(url, filename);
      return;
    }
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function filterNetscapeCookies(text) {
    const out = ["# Netscape HTTP Cookie File"];
    for (const line of text.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const cols = trimmed.split("\t");
      if (cols.length < 7) continue;
      const domain = cols[0].toLowerCase();
      if (domain.includes("youtube.com") || domain.includes("google.com")) {
        out.push(cols.slice(0, 7).join("\t"));
      }
    }
    return out.join("\n") + "\n";
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderJobs() {
    const list = $("jobsList");
    const totalClips = state.jobs.reduce((acc, j) => acc + (j.clips?.length || 0), 0);
    $("libraryMeta").textContent = `${state.jobs.length} video${state.jobs.length === 1 ? "" : "s"} · ${totalClips} clip${totalClips === 1 ? "" : "s"}`;

    const visible = state.jobs.filter((j) => {
      if (state.filter === "active") return j.status === "queued" || j.status === "running";
      if (state.filter === "ready") return j.status === "ready";
      if (state.filter === "failed") return j.status === "failed";
      return true;
    });

    if (!visible.length) {
      list.innerHTML = `<div class="job-card muted">No jobs yet. Paste a YouTube URL or upload a local video to generate clips.</div>`;
      return;
    }

    list.innerHTML = visible.map((job) => {
      const isActive = job.status === "queued" || job.status === "running";
      const clipsHtml = (job.clips || []).map((c) => `
        <div class="clip-card">
          <video src="${escapeHtml(c.video_url)}" controls preload="metadata" ${c.thumbnail_url ? `poster="${escapeHtml(c.thumbnail_url)}"` : ""}></video>
          <div class="clip-body">
            <strong>${escapeHtml(c.title)}</strong>
            <span class="muted">${c.start}s–${c.end}s · ${escapeHtml(c.layout_used)} · score ${c.score}</span>
            <div class="clip-actions">
              <button class="ghost-btn" data-dl="${escapeHtml(c.video_url)}" data-name="${escapeHtml(c.filename)}" type="button">Download</button>
              <button class="ghost-btn" data-edit="${job.id}:${c.index}" type="button">Edit</button>
              <button class="ghost-btn" data-thumb="${job.id}:${c.index}:${escapeHtml(c.title)}" type="button">Thumbnail</button>
              <button class="ghost-btn" data-pub="${job.id}:${c.index}" type="button">Publish</button>
              <button class="ghost-btn" data-del-clip="${job.id}:${c.index}" type="button">Delete</button>
            </div>
          </div>
        </div>
      `).join("");

      return `
        <article class="job-card">
          <div class="job-head">
            <div>
              <div class="job-title">${escapeHtml(job.title || job.url)}</div>
              <div class="muted">${escapeHtml(job.message || "")}</div>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="badge ${job.status}">${escapeHtml(job.status)}</span>
              ${isActive ? `<button class="ghost-btn" data-cancel="${job.id}" type="button">Stop</button>` : ""}
              ${job.status === "ready" && (job.clips || []).length ? `<button class="ghost-btn" data-zip="${job.id}" type="button">ZIP</button>` : ""}
              <button class="ghost-btn" data-del-job="${job.id}" type="button">×</button>
            </div>
          </div>
          ${isActive ? `<div class="progress-bar"><div class="progress-fill" style="width:${job.progress || 0}%"></div></div>` : ""}
          ${job.error ? `<div class="error-box">${escapeHtml(job.error)}${job.error_code === "youtube_auth" ? ` <button class="ghost-btn" data-open-cookies="1" type="button" style="margin-left:8px;">Update cookies</button>` : ""}${job.url && job.url !== "local" ? ` <button class="ghost-btn" data-retry="${job.id}" type="button" style="margin-left:6px;">Retry</button>` : ""}</div>` : ""}
          ${clipsHtml ? `<div class="clips-grid">${clipsHtml}</div>` : ""}
        </article>
      `;
    }).join("");

    list.querySelectorAll("[data-cancel]").forEach((b) =>
      b.addEventListener("click", async () => { await apiJson(`/api/jobs/${b.dataset.cancel}/cancel`, { method: "POST" }); refreshJobs(); })
    );
    list.querySelectorAll("[data-del-job]").forEach((b) =>
      b.addEventListener("click", async () => { await apiJson(`/api/jobs/${b.dataset.delJob}`, { method: "DELETE" }); refreshJobs(); })
    );
    list.querySelectorAll("[data-del-clip]").forEach((b) =>
      b.addEventListener("click", async () => {
        const [jid, idx] = b.dataset.delClip.split(":");
        await apiJson(`/api/jobs/${jid}/clips/${idx}`, { method: "DELETE" });
        refreshJobs();
      })
    );
    list.querySelectorAll("[data-dl]").forEach((b) =>
      b.addEventListener("click", () => downloadFile(b.dataset.dl, b.dataset.name))
    );
    list.querySelectorAll("[data-zip]").forEach((b) =>
      b.addEventListener("click", () => downloadFile(`/api/jobs/${b.dataset.zip}/zip`, `cliphell-${b.dataset.zip}.zip`))
    );
    list.querySelectorAll("[data-thumb]").forEach((b) =>
      b.addEventListener("click", () => {
        const [jid, idx, ...rest] = b.dataset.thumb.split(":");
        state.thumbTarget = { jid, idx: Number(idx) };
        $("thHeadline").value = rest.join(":");
        openModal("thumbModal");
      })
    );
    list.querySelectorAll("[data-edit]").forEach((b) =>
      b.addEventListener("click", () => {
        const [jid, idxStr] = b.dataset.edit.split(":");
        const idx = Number(idxStr);
        const job = state.jobs.find((j) => j.id === jid);
        const clip = job?.clips?.find((c) => c.index === idx);
        if (!clip) return;
        state.editTarget = { jid, idx };
        $("edTitle").value = clip.title || "";
        $("edStart").value = clip.start;
        $("edEnd").value = clip.end;
        $("edHook").value = clip.hook || "";
        $("edTranscript").textContent = "Loading transcript…";
        openModal("editModal");
        apiJson(`/api/jobs/${jid}/transcript?start=${clip.start}&end=${clip.end}`)
          .then((tr) => {
            const text = (tr.words || []).map((w) => w.text).join(" ");
            $("edTranscript").textContent = text || "No transcript words in this range.";
          })
          .catch(() => { $("edTranscript").textContent = "Transcript unavailable."; });
      })
    );
    list.querySelectorAll("[data-pub]").forEach((b) =>
      b.addEventListener("click", async () => {
        const [jid, idxStr] = b.dataset.pub.split(":");
        const idx = Number(idxStr);
        const job = state.jobs.find((j) => j.id === jid);
        const clip = job?.clips?.find((c) => c.index === idx);
        if (!clip) return;
        state.publishTarget = { jid, idx };
        $("pubTitle").value = clip.title || "";
        $("pubDesc").value = clip.description || "";
        $("pubTags").value = (clip.hashtags || []).join(", ");
        try {
          const yt = await apiJson("/api/youtube");
          $("publishStatusBox").textContent = yt.connected ? "✓ YouTube connected" : yt.message;
        } catch (err) {
          $("publishStatusBox").textContent = err.message;
        }
        openModal("publishModal");
      })
    );
    list.querySelectorAll("[data-open-cookies]").forEach((b) =>
      b.addEventListener("click", () => { loadCookiesStatus(); openModal("cookiesModal"); })
    );
    list.querySelectorAll("[data-retry]").forEach((b) =>
      b.addEventListener("click", async () => {
        const job = state.jobs.find((j) => j.id === b.dataset.retry);
        if (!job?.options) return;
        await apiJson("/api/jobs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(job.options),
        });
        refreshJobs();
      })
    );
  }

  async function refreshJobs() {
    try {
      state.jobs = await apiJson("/api/jobs");
      renderJobs();
    } catch (_) {}
  }

  async function loadSettings() {
    const s = await apiJson("/api/settings");
    $("appVersionBadge").textContent = `v${s.app_version}`;
    $("stProvider").value = s.ai_provider || "";
    $("stWhisperModel").value = s.whisper_model;
    $("stWhisperDevice").value = s.whisper_device;
    $("stBeam").value = String(s.whisper_beam_size);
    $("stOllamaModel").value = s.ollama_model;
    $("dataDirLabel").textContent = s.data_dir;
    $("gpuStatusLine").textContent = s.cuda_available
      ? `Runtime: ${s.whisper_runtime} — NVIDIA CUDA 12 ready`
      : s.cuda_needs_runtime
        ? `Runtime: ${s.whisper_runtime} — NVIDIA GPU detected (install CUDA 12 runtime in System Setup)`
        : `Runtime: ${s.whisper_runtime}`;
    return s;
  }

  async function loadSetupStatus(autoPrompt = false) {
    const env = await apiJson("/api/setup/status");
    state.lastEnv = env;
    state.envReady = Boolean(env.ready && !env.cuda.needs_runtime);

    const missing = [];
    if (!env.ffmpeg.ok) missing.push("ffmpeg (libass)");
    if (!env.whisper.ok) missing.push(`Whisper (${env.whisper.model})`);
    if (!env.ai.ok) missing.push(env.ai.provider === "ollama" ? `Ollama (${env.ai.model})` : env.ai.provider);
    if (env.cuda.needs_runtime) missing.push("CUDA 12 runtime");

    // Top bar status pill
    const pill = $("engineBadge");
    const dot = $("engineDot");
    const txt = $("engineText");
    if (missing.length) {
      pill.classList.add("warn");
      dot.className = "dot warn";
      txt.textContent = "Setup needed";
      $("setupBanner").classList.remove("hidden");
      $("setupBannerDetail").textContent = `Missing: ${missing.join(", ")}`;
    } else {
      pill.classList.remove("warn");
      dot.className = "dot ok";
      txt.textContent = `${env.ai.model} (${env.ai.provider})`;
      $("setupBanner").classList.add("hidden");
    }

    // Modal checklist
    const rows = [
      ["ffmpeg (libass)", env.ffmpeg.ok, env.ffmpeg.detail],
      ["JS runtime (YouTube)", env.js_runtime.ok, env.js_runtime.detail],
      [`Whisper (${env.whisper.model})`, env.whisper.ok, env.whisper.detail],
      [`AI (${env.ai.provider})`, env.ai.ok, env.ai.detail],
      ["GPU / CUDA", !env.cuda.needs_runtime, env.cuda.detail],
    ];
    $("setupChecks").innerHTML = rows.map(([name, ok, detail]) => `
      <div class="check-item">
        <span><strong>${escapeHtml(name)}</strong></span>
        <span class="check-status ${ok ? "ok" : "warn"}">${escapeHtml(detail)}</span>
      </div>
    `).join("");

    // Progress bar / error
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

  // Generate clips (prompt setup first if Whisper isn't cached yet)
  $("btnGenerate").addEventListener("click", async () => {
    const env = await loadSetupStatus(false);
    if (!env.ffmpeg.ok || !env.whisper.ok) {
      openModal("setupModal");
      return;
    }
    const common = {
      clip_count: state.clipCount,
      min_len: state.minLen,
      max_len: state.maxLen,
      style: state.style,
      layout: state.layout,
      aspect: state.aspect,
      trim_pauses: $("optTrim").checked,
      highlight_keywords: $("optKeywords").checked,
      emoji: $("optEmoji").checked,
      hook: $("optHook").checked,
      thumbnail: $("optThumb").checked,
      prompt: $("optPrompt").value.trim(),
      start_time: $("optStartTime").value !== "" ? Number($("optStartTime").value) : null,
      end_time: $("optEndTime").value !== "" ? Number($("optEndTime").value) : null,
    };
    try {
      if (state.sourceMode === "url") {
        const url = $("inputUrl").value.trim();
        if (!url) return alert("Enter a YouTube URL.");
        await apiJson("/api/jobs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url, ...common }),
        });
        $("inputUrl").value = "";
      } else {
        const file = $("inputFile").files?.[0];
        if (!file) return alert("Select a local video file.");
        const fd = new FormData();
        fd.append("file", file);
        Object.entries(common).forEach(([k, v]) => {
          if (v !== null) fd.append(k, String(v));
        });
        await apiJson("/api/jobs/upload", { method: "POST", body: fd });
        $("inputFile").value = "";
      }
      refreshJobs();
    } catch (err) {
      alert(err.message);
    }
  });

  // Top bar & setup modal triggers
  $("engineBadge").addEventListener("click", async () => { await loadSetupStatus(false); openModal("setupModal"); });
  $("btnBannerSetup").addEventListener("click", async () => { await loadSetupStatus(false); openModal("setupModal"); });
  $("btnRecheckEnv").addEventListener("click", () => loadSetupStatus(false));

  $("btnSettings").addEventListener("click", async () => { await loadSettings(); openModal("settingsModal"); });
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
    $("stGeminiKey").value = "";
    $("stClaudeKey").value = "";
    await loadSettings();
    await loadSetupStatus(false);
    closeModal("settingsModal");
  });
  $("btnClearGemini").addEventListener("click", async () => {
    await apiJson("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ clear_gemini: true }) });
    $("stGeminiKey").value = "";
    await loadSettings();
  });
  $("btnClearClaude").addEventListener("click", async () => {
    await apiJson("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ clear_claude: true }) });
    $("stClaudeKey").value = "";
    await loadSettings();
  });
  $("btnOpenDataDir").addEventListener("click", () => window.pywebview?.api?.open_data_dir?.());
  $("btnOpenSetup").addEventListener("click", async () => {
    closeModal("settingsModal");
    await loadSetupStatus(false);
    openModal("setupModal");
  });
  $("btnPrepareEnv").addEventListener("click", async () => {
    const env = await loadSetupStatus(false);
    await apiJson("/api/setup/prepare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        install_ollama: env.ai.provider === "ollama" && !env.ai.ollama_installed,
        download_whisper: !env.whisper.ok,
        pull_llm: env.ai.provider === "ollama" && !env.ai.model_ready,
        install_cuda: Boolean(env.cuda.needs_runtime),
      }),
    });
    clearInterval(state.setupTimer);
    state.setupTimer = setInterval(async () => {
      const next = await loadSetupStatus(false);
      if (!next.task?.running) {
        clearInterval(state.setupTimer);
        state.setupTimer = null;
        loadSettings();
      }
    }, 1000);
    await loadSetupStatus(false);
  });

  // Cookies
  $("btnCookies").addEventListener("click", async () => { await loadCookiesStatus(); openModal("cookiesModal"); });
  $("btnUploadCookies").addEventListener("click", async () => {
    const file = $("cookiesFile").files?.[0];
    if (!file) return;
    let content = await file.text();
    if (new Blob([content]).size > 1024 * 1024) content = filterNetscapeCookies(content);
    const fd = new FormData();
    fd.append("file", new Blob([content], { type: "text/plain" }), "cookies.txt");
    try {
      await apiJson("/api/cookies", { method: "POST", body: fd });
      await loadCookiesStatus();
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnImportBrowserCookies").addEventListener("click", async () => {
    try {
      await apiJson("/api/cookies/browser", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ browser: $("cookieBrowser").value }),
      });
      await loadCookiesStatus();
    } catch (err) {
      alert(err.message);
    }
  });
  $("btnClearCookies").addEventListener("click", async () => {
    await apiJson("/api/cookies", { method: "DELETE" });
    await loadCookiesStatus();
  });
  $("btnYtSignin").addEventListener("click", async () => {
    if (!window.pywebview?.api?.youtube_signin) return;
    await window.pywebview.api.youtube_signin();
    await loadCookiesStatus();
  });

  // Thumbnail, Edit, Publish
  $("btnRenderThumb").addEventListener("click", async () => {
    if (!state.thumbTarget) return;
    const { jid, idx } = state.thumbTarget;
    await apiJson(`/api/jobs/${jid}/clips/${idx}/thumbnail`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        headline: $("thHeadline").value.trim(),
        style: $("thStyle").value,
        position: $("thPosition").value,
      }),
    });
    closeModal("thumbModal");
    refreshJobs();
  });
  $("btnSaveClipEdit").addEventListener("click", async () => {
    if (!state.editTarget) return;
    const { jid, idx } = state.editTarget;
    try {
      $("btnSaveClipEdit").disabled = true;
      await apiJson(`/api/jobs/${jid}/clips/${idx}/edit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: $("edTitle").value.trim(),
          start: Number($("edStart").value),
          end: Number($("edEnd").value),
          text: $("edHook").value.trim(),
        }),
      });
      closeModal("editModal");
      refreshJobs();
    } catch (err) {
      alert(err.message);
    } finally {
      $("btnSaveClipEdit").disabled = false;
    }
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
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: $("pubTitle").value.trim(),
          description: $("pubDesc").value.trim(),
          hashtags: tags,
          privacy: $("pubPrivacy").value,
        }),
      });
      closeModal("publishModal");
      alert("Uploaded to YouTube Shorts.");
    } catch (err) {
      alert(err.message);
    }
  });

  // Desktop window controls
  window.addEventListener("pywebviewready", async () => {
    const tag = await window.pywebview.api.platform_tag();
    if (tag === "win" || tag === "linux") {
      $("winControls").classList.remove("hidden");
      $("winMin").addEventListener("click", () => window.pywebview.api.minimize_window());
      $("winMax").addEventListener("click", () => window.pywebview.api.toggle_maximize());
      $("winClose").addEventListener("click", () => window.pywebview.api.close_window());
    }
    $("btnYtSignin").classList.remove("hidden");
  });

  // Boot
  loadSettings();
  loadCookiesStatus().catch(() => {});
  loadSetupStatus(true).catch(() => {});
  refreshJobs();
  setInterval(refreshJobs, 2500);
})();
