// KokoroVoice reader. Mounted by st.components.v2, so this DOM and its <audio>
// element survive Streamlit reruns; `data` updates are applied in place.
//
// Audio for each chunk is generated on the server in the background and
// written next to a manifest.json. The player polls that manifest, plays chunks
// as soon as they exist, and reports progress back to Python with
// setTriggerValue('event', ...).

const DEFAULT_RATE = 0.03;    // compute seconds per character until the server reports one
const SPOKEN_PER_CHAR = 0.066; // spoken seconds per character at speed 1.0
const LEAD = 0.08;            // silence Kokoro leaves before the first word

const ICONS = {
  prev: '<svg viewBox="0 0 24 24"><path d="M6 5v14"/><path class="f" d="M19 5.5 9 12l10 6.5z"/></svg>',
  back: '<svg viewBox="0 0 24 24"><path d="M12 6l-6 6 6 6M19 6l-6 6 6 6"/></svg>',
  play: '<svg viewBox="0 0 24 24"><path class="f" d="M7 4.5v15l13-7.5z"/></svg>',
  pause: '<svg viewBox="0 0 24 24"><path class="f" d="M6.5 5h4v14h-4zM13.5 5h4v14h-4z"/></svg>',
  fwd: '<svg viewBox="0 0 24 24"><path d="M5 6l6 6-6 6M12 6l6 6-6 6"/></svg>',
  next: '<svg viewBox="0 0 24 24"><path d="M18 5v14"/><path class="f" d="M5 5.5 15 12 5 18.5z"/></svg>',
};

const SKELETON = `
<div class="kv">
  <div class="head">
    <div class="head-row"><div class="title"></div><div class="read-text"></div></div>
    <div class="section"></div>
    <div class="read-bar"><i></i></div>
  </div>
  <div class="text" lang=""></div>
  <div class="dock">
    <div class="status"><span class="status-text"></span><div class="status-bar"><i></i></div><button class="retry" type="button"></button></div>
    <div class="timeline"><div class="track"><i class="buf"></i><i class="played"></i></div><div class="knob"></div>
      <input class="seek" type="range" min="0" max="1000" value="0"></div>
    <div class="times"><span class="elapsed">0:00</span><span class="duration">0:00</span></div>
    <div class="controls">
      <button type="button" data-act="prev">${ICONS.prev}</button>
      <button type="button" data-act="back">${ICONS.back}</button>
      <button type="button" data-act="toggle" class="main">${ICONS.play}</button>
      <button type="button" data-act="fwd">${ICONS.fwd}</button>
      <button type="button" data-act="next">${ICONS.next}</button>
    </div>
  </div>
  <audio preload="auto" playsinline></audio>
</div>`;

const fmt = (seconds) => {
  const s = Math.max(0, Math.round(Number.isFinite(seconds) ? seconds : 0));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

const wordWeight = (word) => {
  let weight = word.length + 1;
  if (/[,;:]["»”')]*$/.test(word)) weight += 3;
  if (/[.!?…]["»”')]*$/.test(word)) weight += 6;
  return weight;
};

function silentWavUrl() {
  const samples = 2400;
  const buffer = new ArrayBuffer(44 + samples * 2);
  const view = new DataView(buffer);
  const ascii = (offset, text) => { for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i)); };
  ascii(0, "RIFF"); view.setUint32(4, 36 + samples * 2, true); ascii(8, "WAVE"); ascii(12, "fmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, 24000, true); view.setUint32(28, 48000, true); view.setUint16(32, 2, true);
  view.setUint16(34, 16, true); ascii(36, "data"); view.setUint32(40, samples * 2, true);
  return URL.createObjectURL(new Blob([buffer], { type: "audio/wav" }));
}

class Reader {
  constructor(host) {
    this.host = host;
    const wrapper = document.createElement("div");
    wrapper.innerHTML = SKELETON;
    host.appendChild(wrapper);
    const $ = (selector) => wrapper.querySelector(selector);
    this.el = {
      root: $(".kv"), title: $(".title"), section: $(".section"), readText: $(".read-text"),
      readFill: $(".read-bar i"), text: $(".text"), status: $(".status"), statusText: $(".status-text"),
      statusBar: $(".status-bar"), statusFill: $(".status-bar i"), retry: $(".retry"),
      buf: $(".buf"), played: $(".played"), knob: $(".knob"), seek: $(".seek"),
      elapsed: $(".elapsed"), duration: $(".duration"), toggle: $('[data-act="toggle"]'),
      prev: $('[data-act="prev"]'), back: $('[data-act="back"]'), fwd: $('[data-act="fwd"]'), next: $('[data-act="next"]'),
    };
    this.audio = $("audio");
    this.silent = silentWavUrl();
    this.job = null; this.sectionKey = null; this.chunks = []; this.cur = 0;
    this.wantPlay = false; this.waiting = false; this.loaded = -1; this.pendingRatio = 0;
    this.manifest = null; this.blobs = new Map(); this.durations = new Map();
    this.rate = null; this.nowWord = null; this.userScrollUntil = 0; this.seeking = false;
    this.sequence = 0; this.height = 0;
    this.bind();
    this.timer = setInterval(() => this.tick(), 150);
  }

  bind() {
    const { el, audio } = this;
    el.toggle.onclick = () => this.toggle();
    el.prev.onclick = () => this.previous();
    el.next.onclick = () => this.nextChunk();
    el.back.onclick = () => this.seekBy(-10);
    el.fwd.onclick = () => this.seekBy(10);
    el.retry.onclick = () => this.send({ type: "retry", index: this.cur });
    el.seek.addEventListener("input", () => { this.seeking = true; this.renderTimeline(Number(el.seek.value) / 1000); });
    el.seek.addEventListener("change", () => {
      this.seeking = false;
      this.wantPlay = this.wantPlay || !audio.paused;
      this.seekTo((Number(el.seek.value) / 1000) * this.totalTime());
    });
    el.text.addEventListener("click", (event) => {
      const word = event.target.closest(".w");
      if (!word) return;
      const index = Number(word.dataset.i);
      const k = Number(word.dataset.k);
      this.unlock();
      this.wantPlay = true;
      this.load(index, k ? this.chunks[index].cum[k - 1] : 0, true);
    });
    const markUserScroll = () => { this.userScrollUntil = performance.now() + 4000; };
    el.text.addEventListener("wheel", markUserScroll, { passive: true });
    el.text.addEventListener("touchmove", markUserScroll, { passive: true });
    audio.addEventListener("loadedmetadata", () => {
      if (this.loaded < 0) return;
      this.durations.set(this.loaded, audio.duration);
      if (this.pendingRatio > 0) audio.currentTime = this.timeForRatio(this.loaded, this.pendingRatio);
      this.pendingRatio = 0;
    });
    audio.addEventListener("ended", () => this.ended());
    audio.addEventListener("play", () => this.renderButtons());
    audio.addEventListener("pause", () => this.renderButtons());
    window.addEventListener("resize", () => this.fit());
    if (window.visualViewport) window.visualViewport.addEventListener("resize", () => this.fit());
  }

  // ----- data from Python -------------------------------------------------
  update(data, send) {
    this.sendTrigger = send;
    this.data = data;
    this.labels = data.labels || {};
    const { el } = this;
    el.title.textContent = data.title || "";
    el.section.textContent = data.section || "";
    el.readText.textContent = data.readText || "";
    el.readFill.style.width = `${Math.round((data.readRatio || 0) * 100)}%`;
    el.retry.textContent = this.labels.retry || "Retry";
    el.text.setAttribute("lang", data.lang || "");
    for (const [name, label] of Object.entries(this.labels.buttons || {})) {
      if (el[name]) { el[name].setAttribute("aria-label", label); el[name].title = label; }
    }

    if (data.sectionKey !== this.sectionKey) {
      this.sectionKey = data.sectionKey;
      this.buildText(data.chunks || []);
      this.cur = Math.max(0, Math.min(data.start || 0, Math.max(0, this.chunks.length - 1)));
      this.durations.clear();
      this.resetJob(data);
    } else if (data.job !== this.job) {
      // Same text, new voice or mood: keep the position, regenerate audio.
      this.durations.clear();
      this.resetJob(data);
    }
    this.speed = data.speed || 1;
    this.markHeard(data.heard || []);
    this.renderStatus();
    this.fit();
  }

  resetJob(data) {
    const continuePlaying = this.wantPlay || !!data.autoplay;
    this.job = data.job;
    this.base = data.base;
    this.manifest = null;
    this.expiredSent = false;
    this.pollFailures = 0;
    this.unreachable = false;
    for (const url of this.blobs.values()) URL.revokeObjectURL(url);
    this.blobs.clear();
    this.audio.pause();
    this.loaded = -1;
    this.wantPlay = continuePlaying;
    this.for_each_chunk((chunk) => chunk.el.classList.add("pending"));
    if (this.chunks.length) this.load(this.cur, 0, false);
    this.poll();
    this.renderButtons();
  }

  // ----- transcript ------------------------------------------------------
  buildText(rows) {
    const { text } = this.el;
    text.textContent = "";
    text.scrollTop = 0;
    this.chunks = [];
    this.nowWord = null;
    if (!rows.length) {
      const empty = document.createElement("div");
      empty.className = "empty";
      empty.textContent = this.labels.empty || "";
      text.appendChild(empty);
      return;
    }
    let paragraph = null;
    let lastPage = null;
    rows.forEach(([content, startsParagraph, page], index) => {
      if (page !== null && page !== undefined && page !== lastPage) {
        const marker = document.createElement("div");
        marker.className = "pg";
        marker.textContent = `${this.labels.page || "Page"} ${page}`;
        text.appendChild(marker);
        lastPage = page;
        paragraph = null;
      }
      if (startsParagraph || !paragraph) {
        paragraph = document.createElement("p");
        text.appendChild(paragraph);
      } else {
        paragraph.appendChild(document.createTextNode(" "));
      }
      const span = document.createElement("span");
      span.className = "ck pending";
      const words = [];
      const weights = [];
      for (const token of content.split(/(\s+)/)) {
        if (!token) continue;
        if (/^\s+$/.test(token)) { span.appendChild(document.createTextNode(" ")); continue; }
        const word = document.createElement("span");
        word.className = "w";
        word.textContent = token;
        word.dataset.i = String(index);
        word.dataset.k = String(words.length);
        span.appendChild(word);
        words.push(word);
        weights.push(wordWeight(token));
      }
      const total = weights.reduce((a, b) => a + b, 0) || 1;
      let running = 0;
      const cum = weights.map((w) => (running += w) / total);
      const nextStartsParagraph = rows[index + 1] ? !!rows[index + 1][1] : true;
      paragraph.appendChild(span);
      this.chunks.push({ el: span, words, cum, chars: content.length, pause: nextStartsParagraph ? 0.45 : 0.18 });
    });
  }

  for_each_chunk(fn) { this.chunks.forEach(fn); }

  markHeard(heard) {
    const set = new Set(heard);
    this.chunks.forEach((chunk, index) => chunk.el.classList.toggle("done", set.has(index) && index !== this.cur));
  }

  markCurrent() {
    this.chunks.forEach((chunk, index) => chunk.el.classList.toggle("cur", index === this.cur));
    if (this.nowWord) { this.nowWord.classList.remove("now"); this.nowWord = null; }
  }

  highlight() {
    const chunk = this.chunks[this.cur];
    if (!chunk || this.loaded !== this.cur || !chunk.words.length) return;
    const duration = this.durations.get(this.cur) || this.audio.duration;
    if (!duration) return;
    const speaking = Math.max(0.3, duration - chunk.pause - LEAD);
    const ratio = Math.min(1, Math.max(0, (this.audio.currentTime - LEAD) / speaking));
    let k = chunk.cum.findIndex((edge) => edge > ratio);
    if (k < 0) k = chunk.words.length - 1;
    const word = chunk.words[k];
    if (word === this.nowWord) return;
    if (this.nowWord) this.nowWord.classList.remove("now");
    word.classList.add("now");
    this.nowWord = word;
    this.follow(word);
  }

  follow(element) {
    if (performance.now() < this.userScrollUntil) return;
    const box = this.el.text;
    const top = element.offsetTop;
    const view = box.clientHeight;
    if (top < box.scrollTop + view * 0.15 || top > box.scrollTop + view * 0.65) {
      box.scrollTo({ top: Math.max(0, top - view * 0.3), behavior: "smooth" });
    }
  }

  // ----- audio -----------------------------------------------------------
  readyName(index) {
    return this.manifest && this.manifest.ready ? this.manifest.ready[String(index)] : undefined;
  }

  async blob(index) {
    if (this.blobs.has(index)) return this.blobs.get(index);
    const name = this.readyName(index);
    const job = this.job;
    const response = await fetch(this.base + name, { cache: "force-cache" });
    if (!response.ok) throw new Error(`audio ${response.status}`);
    const bytes = await response.arrayBuffer();
    const url = URL.createObjectURL(new Blob([bytes], { type: name.endsWith(".mp3") ? "audio/mpeg" : "audio/wav" }));
    if (job !== this.job) { URL.revokeObjectURL(url); throw new Error("stale"); }
    this.blobs.set(index, url);
    return url;
  }

  prefetch() {
    for (let i = this.cur; i <= this.cur + 2 && i < this.chunks.length; i++) {
      if (this.readyName(i) && !this.blobs.has(i)) this.blob(i).catch(() => {});
    }
    for (const [index, url] of this.blobs) {
      if (index < this.cur - 2 || index > this.cur + 4) { URL.revokeObjectURL(url); this.blobs.delete(index); }
    }
  }

  load(index, ratio = 0, report = false) {
    if (!this.chunks.length) return;
    index = Math.max(0, Math.min(index, this.chunks.length - 1));
    this.cur = index;
    this.pendingRatio = ratio;
    this.markCurrent();
    this.follow(this.chunks[index].el);
    if (report) this.send({ type: "at", index });
    if (this.loaded === index && this.audio.src) {
      this.audio.currentTime = ratio > 0 ? this.timeForRatio(index, ratio) : 0;
      this.pendingRatio = 0;
      if (this.wantPlay) this.playSafe();
      return;
    }
    this.audio.pause();
    this.loaded = -1;
    if (!this.readyName(index)) {
      this.waiting = true;
      this.renderStatus();
      this.renderButtons();
      return;
    }
    this.waiting = false;
    const job = this.job;
    this.blob(index).then((url) => {
      if (job !== this.job || this.cur !== index) return;
      this.loaded = index;
      this.audio.src = url;
      this.audio.load();
      if (this.wantPlay) this.playSafe();
      this.renderButtons();
    }).catch(() => {
      if (job !== this.job || this.cur !== index) return;
      this.waiting = true;
      this.renderStatus();
    });
    this.prefetch();
  }

  playSafe() {
    const attempt = this.audio.play();
    if (attempt && attempt.catch) {
      attempt.catch(() => {
        // Autoplay was blocked: wait for a tap on play.
        this.wantPlay = false;
        this.renderButtons();
      });
    }
  }

  unlock() {
    // iOS only lets an <audio> element start later (after a fetch) if it
    // was started once inside a tap. Play a short silence to unlock it.
    if (this.unlocked) return;
    this.unlocked = true;
    if (this.loaded < 0) {
      this.audio.src = this.silent;
      this.audio.play().catch(() => {});
    }
  }

  toggle() {
    if (!this.chunks.length) return;
    if (this.wantPlay) {
      this.wantPlay = false;
      this.audio.pause();
    } else {
      this.wantPlay = true;
      this.unlock();
      if (this.loaded === this.cur) this.playSafe();
      else this.load(this.cur, this.pendingRatio);
    }
    this.renderButtons();
  }

  ended() {
    if (this.loaded !== this.cur) return; // the unlock silence ended
    const index = this.cur;
    const last = index + 1 >= this.chunks.length;
    this.send({ type: "progress", heard: index, at: last ? index : index + 1 });
    this.chunks[index].el.classList.add("done");
    if (!last) {
      this.load(index + 1, 0);
    } else {
      this.wantPlay = this.data && this.data.hasNext;
      this.renderButtons();
      this.send({ type: "end" });
    }
  }

  previous() {
    if (this.loaded === this.cur && this.audio.currentTime > 2.5) { this.audio.currentTime = 0; return; }
    if (this.cur > 0) { this.load(this.cur - 1, 0, true); return; }
    if (this.data && this.data.hasPrev) this.send({ type: "prev" });
  }

  nextChunk() {
    if (this.cur + 1 < this.chunks.length) { this.load(this.cur + 1, 0, true); return; }
    if (this.data && this.data.hasNext) this.send({ type: "end" });
  }

  // ----- section timeline (estimated until each chunk's length is known) -
  estimate(index) {
    if (this.durations.has(index)) return this.durations.get(index);
    let knownTime = 0; let knownChars = 0;
    for (const [i, seconds] of this.durations) { knownTime += seconds; knownChars += this.chunks[i].chars; }
    const perChar = knownChars > 200 ? knownTime / knownChars : SPOKEN_PER_CHAR / (this.speed || 1);
    return this.chunks[index].chars * perChar + this.chunks[index].pause;
  }

  timeForRatio(index, ratio) {
    const duration = this.durations.get(index) || this.estimate(index);
    return LEAD + ratio * Math.max(0.3, duration - this.chunks[index].pause - LEAD);
  }

  totalTime() {
    let total = 0;
    for (let i = 0; i < this.chunks.length; i++) total += this.estimate(i);
    return total;
  }

  position() {
    let before = 0;
    for (let i = 0; i < this.cur; i++) before += this.estimate(i);
    const inside = this.loaded === this.cur ? this.audio.currentTime || 0 : this.pendingRatio * this.estimate(this.cur);
    return before + inside;
  }

  seekTo(seconds) {
    if (!this.chunks.length) return;
    let start = 0;
    for (let i = 0; i < this.chunks.length; i++) {
      const length = this.estimate(i);
      if (seconds < start + length || i === this.chunks.length - 1) {
        const offset = Math.max(0, seconds - start);
        if (i === this.cur && this.loaded === i) {
          this.audio.currentTime = Math.min(offset, (this.audio.duration || length) - 0.05);
          if (this.wantPlay) this.playSafe();
        } else {
          const speaking = Math.max(0.3, length - this.chunks[i].pause - LEAD);
          this.load(i, Math.min(0.99, Math.max(0, (offset - LEAD) / speaking)), true);
        }
        return;
      }
      start += length;
    }
  }

  seekBy(delta) {
    this.seekTo(Math.max(0, Math.min(this.totalTime() - 0.1, this.position() + delta)));
  }

  // ----- manifest polling --------------------------------------------------
  poll() {
    clearTimeout(this.pollTimer);
    const job = this.job;
    if (!job) return;
    const run = async () => {
      if (job !== this.job) return;
      let failed = false;
      try {
        const response = await fetch(`${this.base}manifest.json?t=${Date.now()}`, { cache: "no-store" });
        if (job !== this.job) return;
        if (response.status === 404) {
          // The server dropped this audio (restart or cleanup): ask for a new job.
          failed = true;
          if (!this.expiredSent) { this.expiredSent = true; this.send({ type: "at", index: this.cur }); }
        } else if (response.ok) {
          // A proxy may answer an unknown path with an HTML page: that is a
          // failure too, not a manifest.
          this.onManifest(JSON.parse(await response.text()));
          this.pollFailures = 0;
        } else {
          failed = true;
        }
      } catch (error) {
        failed = true;
      }
      if (job !== this.job) return;
      if (failed) {
        this.pollFailures = (this.pollFailures || 0) + 1;
        if (this.pollFailures === 8) {
          console.warn(`KokoroVoice: cannot read ${this.base}manifest.json — is server.enableStaticServing on?`);
          this.unreachable = true;
          this.renderStatus();
        }
      }
      if (this.manifest && this.manifest.status === "done") return;
      const busy = this.waiting || (this.manifest && ["loading", "generating"].includes(this.manifest.status));
      const backoff = failed ? Math.min(8000, 700 * 2 ** Math.min(4, this.pollFailures)) : 0;
      this.pollTimer = setTimeout(run, backoff || (document.hidden ? 4000 : busy ? 700 : 2000));
    };
    run();
  }

  onManifest(manifest) {
    this.manifest = manifest;
    if (manifest.rate) this.rate = manifest.rate;
    this.chunks.forEach((chunk, index) => chunk.el.classList.toggle("pending", !manifest.ready[String(index)]));
    if (this.waiting && this.readyName(this.cur)) this.load(this.cur, this.pendingRatio);
    else this.prefetch();
    this.renderStatus();
  }

  // ----- rendering -------------------------------------------------------
  setStatus(text, progress, extraClass = "") {
    const { el } = this;
    el.statusText.textContent = text;
    el.status.className = `status ${progress === null ? "" : "busy"} ${extraClass}`;
    el.statusBar.classList.toggle("indeterminate", progress === -1);
    if (progress !== null && progress >= 0) el.statusFill.style.width = `${Math.round(progress * 100)}%`;
    else if (progress === -1) el.statusFill.style.width = "";
  }

  renderStatus() {
    const L = this.labels;
    const m = this.manifest || {};
    const total = this.chunks.length;
    const ready = m.ready ? Object.keys(m.ready).length : 0;
    if (!total) { this.setStatus(L.empty || "", null); return; }
    if (this.unreachable && !this.manifest) {
      this.setStatus(L.unreachable || "Audio not reachable", null, "error");
      return;
    }
    if (m.status === "error" && (this.waiting || !this.readyName(this.cur))) {
      this.setStatus(L.error || "Error", null, "error");
      return;
    }
    if (this.waiting || !this.manifest) {
      if (!this.manifest || m.status === "loading") {
        this.setStatus(L.loadingModel || "Loading…", -1);
      } else if (m.working === this.cur) {
        if (this.waitIndex !== this.cur) { this.waitIndex = this.cur; this.waitStart = performance.now(); }
        const expected = Math.max(1.5, (this.rate || DEFAULT_RATE) * (m.workingChars || this.chunks[this.cur].chars));
        const elapsed = (performance.now() - this.waitStart) / 1000;
        const left = Math.max(1, Math.ceil(expected - elapsed));
        this.setStatus(`${L.preparing || "Preparing"} · ~${left} s`, Math.min(0.95, elapsed / expected));
      } else {
        this.setStatus(L.queued || "…", -1);
      }
      return;
    }
    if (this.data && this.data.finished && this.cur + 1 >= total && this.audio.paused) {
      this.setStatus(L.finished || "", null);
      return;
    }
    const label = (L.ready || "{n}/{t}").replace("{n}", ready).replace("{t}", total);
    const progress = ready >= total ? null : ready / total;
    this.setStatus(label, progress);
  }

  renderButtons() {
    const playing = !this.audio.paused || (this.wantPlay && this.waiting);
    this.el.toggle.innerHTML = playing ? ICONS.pause : ICONS.play;
    const L = this.labels.buttons || {};
    this.el.toggle.setAttribute("aria-label", playing ? L.pause || "Pause" : L.toggle || "Play");
    const hasText = this.chunks.length > 0;
    this.el.toggle.disabled = !hasText;
    this.el.back.disabled = !hasText;
    this.el.fwd.disabled = !hasText;
    this.el.prev.disabled = !hasText && !(this.data && this.data.hasPrev);
    this.el.next.disabled = !(this.data && this.data.hasNext) && this.cur + 1 >= this.chunks.length;
  }

  renderTimeline(forcedRatio) {
    const total = this.totalTime();
    const ratio = forcedRatio !== undefined ? forcedRatio : (total ? this.position() / total : 0);
    const percent = `${(Math.min(1, ratio) * 100).toFixed(2)}%`;
    this.el.played.style.width = percent;
    this.el.knob.style.left = percent;
    if (!this.seeking) this.el.seek.value = String(Math.round(ratio * 1000));
    let buffered = 0;
    let i = 0;
    for (; i < this.chunks.length && this.readyName(i); i++) buffered += this.estimate(i);
    if (i <= this.cur) {
      buffered = 0;
      for (let j = 0; j < this.cur; j++) buffered += this.estimate(j);
      for (let j = this.cur; j < this.chunks.length && this.readyName(j); j++) buffered += this.estimate(j);
    }
    this.el.buf.style.width = `${total ? Math.min(100, (buffered / total) * 100) : 0}%`;
    this.el.elapsed.textContent = fmt(ratio * total);
    this.el.duration.textContent = `${this.manifest && this.manifest.status === "done" ? "" : "~"}${fmt(total)}`;
  }

  tick() {
    if (!this.host.isConnected) return;
    this.highlight();
    this.renderTimeline(this.seeking ? Number(this.el.seek.value) / 1000 : undefined);
    if (this.waiting) this.renderStatus();
    this.fitCounter = (this.fitCounter || 0) + 1;
    if (this.fitCounter % 7 === 0) this.fit();
  }

  fit() {
    // Fill the rest of the screen so the page itself never needs to scroll.
    const root = this.el.root;
    let scroller = this.host.host || this.host;
    let offset = 0;
    while (scroller && scroller !== document.body) {
      const style = getComputedStyle(scroller);
      if (/(auto|scroll)/.test(style.overflowY)) { offset = scroller.scrollTop; break; }
      scroller = scroller.parentElement;
    }
    const top = root.getBoundingClientRect().top + offset + window.scrollY;
    const viewport = window.visualViewport ? window.visualViewport.height : window.innerHeight;
    const height = Math.max(300, Math.floor(viewport - top - 10));
    if (Math.abs(height - this.height) > 2) {
      this.height = height;
      root.style.height = `${height}px`;
    }
  }

  send(payload) {
    if (!this.sendTrigger) return;
    this.sequence += 1;
    this.sendTrigger("event", { ...payload, job: this.job, section: this.sectionKey, n: `${Date.now()}-${this.sequence}` });
  }

  destroy() {
    clearInterval(this.timer);
    clearTimeout(this.pollTimer);
    this.job = null;
    this.audio.pause();
    for (const url of this.blobs.values()) URL.revokeObjectURL(url);
    URL.revokeObjectURL(this.silent);
  }
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  let reader = parentElement.__kokoroReader;
  if (!reader) {
    reader = new Reader(parentElement);
    parentElement.__kokoroReader = reader;
  }
  reader.update(data || {}, setTriggerValue);
  return () => {
    // Streamlit calls this on unmount, but also when a stale render is
    // superseded. Only tear down when the element has really left the page.
    setTimeout(() => {
      if (!parentElement.isConnected && parentElement.__kokoroReader === reader) {
        reader.destroy();
        delete parentElement.__kokoroReader;
      }
    }, 0);
  };
}
