/* ==========================================================================
   Sonora Matriks - Vanilla JS Client
   Connects to FastAPI backend (/api/*) and renders both:
   - Tab 01: Pemutar & Rekomendasi (Core Engine)
   - Tab 02: Laboratorium Matriks (7 Materi Aljabar Matriks)
   ========================================================================== */

(() => {
  "use strict";

  const state = {
    users: [],
    songs: [],
    ratingMatrix: [],
    activeUserId: null,
    recommendations: null,
    lab: null,
    scalar: 0.2,
    activeTab: "player",
    // Simulated deck state
    playingSongId: null,
    isPlaying: false,
    currentTimeSec: 0,
    playInterval: null,
    audioEnabled: false,
    audioCtx: null,
    lastFocusedTrigger: null,
  };

  // --- Utility Helpers ---

  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatDuration(seconds) {
    const s = Math.max(0, Math.floor(Number(seconds) || 0));
    const mins = Math.floor(s / 60);
    const rem = s % 60;
    return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function formatNum(val, digits = 4) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
      return "-";
    }
    const num = Number(val);
    if (Math.abs(num) < 1e-10) return "0";
    if (Number.isInteger(num)) return String(num);
    return Number(num.toFixed(digits)).toString();
  }

  function showGlobalFeedback(message, tone = "ok") {
    const el = $("global-feedback");
    if (!el) return;
    el.textContent = message;
    el.className = `status-banner status-${tone}`;
    el.classList.remove("hidden");
  }

  function clearGlobalFeedback() {
    const el = $("global-feedback");
    if (el) el.classList.add("hidden");
  }

  async function apiRequest(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const contentType = res.headers.get("content-type") || "";
    const data = contentType.includes("application/json")
      ? await res.json()
      : await res.text();
    if (!res.ok) {
      const detail = typeof data === "object" && data && data.detail
        ? data.detail
        : `Permintaan gagal (status ${res.status}).`;
      throw new Error(detail);
    }
    return data;
  }

  // --- Theme Management (Light & Dark fully supported, R-21 & R-34) ---

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("sonora-theme", theme);
    } catch (_err) {
      // Abaikan jika storage dibatasi browser
    }
    const nextLabel = theme === "dark" ? "Tema Terang" : "Tema Gelap";
    document.querySelectorAll("[data-theme-label]").forEach((node) => {
      node.textContent = nextLabel;
    });
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(current === "dark" ? "light" : "dark");
  }

  // --- Tab Switching (Core Engine vs Lab Matriks) ---

  function switchTab(tabKey) {
    state.activeTab = tabKey;
    const isPlayer = tabKey === "player";

    $("tab-btn-player").setAttribute("aria-selected", String(isPlayer));
    $("tab-btn-lab").setAttribute("aria-selected", String(!isPlayer));

    $("panel-player").classList.toggle("hidden", !isPlayer);
    $("panel-lab").classList.toggle("hidden", isPlayer);

    if (!isPlayer && state.activeUserId) {
      loadLabData();
    }
  }

  // --- Modal Management (Escape to close, restore focus, R-26 & R-32) ---

  function openModal(modalId, triggerEl) {
    state.lastFocusedTrigger = triggerEl || document.activeElement;
    const modal = $(modalId);
    if (!modal) return;
    modal.classList.remove("hidden");
    const firstInput = modal.querySelector("input, textarea, select, button");
    if (firstInput) firstInput.focus();
  }

  function closeModal(modalId) {
    const modal = $(modalId);
    if (!modal) return;
    modal.classList.add("hidden");
    if (state.lastFocusedTrigger && typeof state.lastFocusedTrigger.focus === "function") {
      state.lastFocusedTrigger.focus();
    }
  }

  function closeAllModals() {
    document.querySelectorAll(".modal-backdrop:not(.hidden)").forEach((el) => {
      el.classList.add("hidden");
    });
    if (state.lastFocusedTrigger && typeof state.lastFocusedTrigger.focus === "function") {
      state.lastFocusedTrigger.focus();
    }
  }

  // --- Optional Web Audio API Studio Tone Preview (Muted by default) ---

  const GENRE_CHORDS = {
    Pop: [261.63, 329.63, 392.0],
    Indie: [220.0, 261.63, 329.63],
    Rock: [196.0, 246.94, 293.66],
    Electronic: [293.66, 369.99, 440.0],
    Jazz: [246.94, 293.66, 369.99, 440.0],
  };

  function playSubtleStudioChord(genre) {
    if (!state.audioEnabled) return;
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) return;
    if (!state.audioCtx) {
      state.audioCtx = new AudioContextClass();
    }
    if (state.audioCtx.state === "suspended") {
      state.audioCtx.resume();
    }
    const freqs = GENRE_CHORDS[genre] || [261.63, 329.63, 392.0];
    const now = state.audioCtx.currentTime;
    freqs.forEach((freq, idx) => {
      const osc = state.audioCtx.createOscillator();
      const gain = state.audioCtx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, now + idx * 0.04);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.exponentialRampToValueAtTime(0.04, now + 0.08 + idx * 0.04);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 1.1);
      osc.connect(gain);
      gain.connect(state.audioCtx.destination);
      osc.start(now + idx * 0.04);
      osc.stop(now + 1.15);
    });
  }

  // --- Simulated Track Deck ---

  function getActiveSong() {
    return state.songs.find((s) => s.song_id === state.playingSongId) || state.songs[0] || null;
  }

  function stopPlaybackTimer() {
    if (state.playInterval) {
      clearInterval(state.playInterval);
      state.playInterval = null;
    }
    state.isPlaying = false;
  }

  function startPlaybackTimer() {
    stopPlaybackTimer();
    const song = getActiveSong();
    if (!song) return;
    state.isPlaying = true;
    playSubtleStudioChord(song.genre);

    state.playInterval = setInterval(() => {
      const currentSong = getActiveSong();
      if (!currentSong) {
        stopPlaybackTimer();
        return;
      }
      state.currentTimeSec += 1;
      if (state.currentTimeSec >= currentSong.duration_sec) {
        state.currentTimeSec = 0;
        stopPlaybackTimer();
        renderDeck();
        renderCatalog();
        return;
      }
      updateDeckProgressOnly();
    }, 1000);
  }

  function selectSongForDeck(songId, autoPlay = false) {
    state.playingSongId = songId;
    state.currentTimeSec = 0;
    if (autoPlay) {
      startPlaybackTimer();
    } else {
      stopPlaybackTimer();
    }
    renderDeck();
    renderCatalog();
  }

  function toggleDeckPlayback() {
    const song = getActiveSong();
    if (!song) return;
    state.playingSongId = song.song_id;
    if (state.isPlaying) {
      stopPlaybackTimer();
    } else {
      startPlaybackTimer();
    }
    renderDeck();
    renderCatalog();
  }

  function stepDeckSong(delta) {
    if (!state.songs.length) return;
    const idx = state.songs.findIndex((s) => s.song_id === state.playingSongId);
    const nextIdx = (idx === -1 ? 0 : idx + delta + state.songs.length) % state.songs.length;
    selectSongForDeck(state.songs[nextIdx].song_id, state.isPlaying);
  }

  function updateDeckProgressOnly() {
    const song = getActiveSong();
    if (!song) return;
    $("deck-seek").max = String(song.duration_sec);
    $("deck-seek").value = String(state.currentTimeSec);
    $("deck-time-current").textContent = formatDuration(state.currentTimeSec);
    $("deck-time-total").textContent = formatDuration(song.duration_sec);
  }

  function renderDeck() {
    const song = getActiveSong();
    if (!song) {
      $("deck-song-id").textContent = "-";
      $("deck-song-title").textContent = "Belum ada lagu pada katalog";
      $("deck-song-meta").textContent = "Tambahkan lagu baru untuk menjalankan simulasi.";
      $("deck-quick-rating").innerHTML = "";
      return;
    }

    state.playingSongId = song.song_id;
    $("deck-song-id").textContent = `${song.song_id} · ${state.isPlaying ? "Sedang Diputar (Simulasi)" : "Siap Diputar"}`;
    $("deck-song-title").textContent = song.title;
    $("deck-song-meta").textContent =
      `${song.artist} · ${song.genre} · ${song.year} · Popularitas ${song.popularity}/100`;

    updateDeckProgressOnly();
    $("btn-deck-play").textContent = state.isPlaying ? "Jeda Simulasi" : "Putar Simulasi";

    const activeUser = state.users.find((u) => u.user_id === state.activeUserId);
    $("deck-rating-user").textContent = activeUser ? `${activeUser.user_id} (${activeUser.user_name})` : "-";

    const uIdx = state.users.findIndex((u) => u.user_id === state.activeUserId);
    const sIdx = state.songs.findIndex((s) => s.song_id === song.song_id);
    const currentRating =
      uIdx >= 0 && sIdx >= 0 && state.ratingMatrix[uIdx]
        ? state.ratingMatrix[uIdx][sIdx]
        : null;

    $("deck-quick-rating").innerHTML = buildRatingButtonsHtml(song.song_id, currentRating, "deck");
  }

  // --- Data Loading ---

  async function loadInitialState(preserveUserId = null) {
    try {
      const data = await apiRequest("/api/state");
      state.users = data.users;
      state.songs = data.songs;
      state.ratingMatrix = data.rating_matrix;

      if (preserveUserId && state.users.some((u) => u.user_id === preserveUserId)) {
        state.activeUserId = preserveUserId;
      } else if (!state.activeUserId || !state.users.some((u) => u.user_id === state.activeUserId)) {
        state.activeUserId = state.users.length ? state.users[0].user_id : null;
      }

      if (!state.playingSongId && state.songs.length) {
        state.playingSongId = state.songs[0].song_id;
      }

      renderUserSelector();
      renderGenreFilterOptions();
      renderDeck();
      renderCatalog();

      if (state.activeUserId) {
        await loadRecommendations();
        if (state.activeTab === "lab") {
          await loadLabData();
        }
      }
    } catch (err) {
      showGlobalFeedback(`Gagal memuat data aplikasi: ${err.message}`, "err");
    }
  }

  async function loadRecommendations() {
    if (!state.activeUserId) return;
    $("recommendations-container").innerHTML =
      '<div class="surface-card p-6 text-sm text-ink-2">Menghitung rekomendasi lagu dari backend Python...</div>';

    try {
      const rec = await apiRequest(`/api/recommendations/${encodeURIComponent(state.activeUserId)}`);
      state.recommendations = rec;
      renderRecommendations();
      renderUserVectorCard();
    } catch (err) {
      $("recommendations-container").innerHTML = `
        <div class="status-banner status-err" role="alert">
          Gagal menghitung rekomendasi: ${escapeHtml(err.message)}. Periksa koneksi server Python lalu muat ulang.
        </div>`;
    }
  }

  async function loadLabData() {
    if (!state.activeUserId) return;
    $("lab-loading-banner").classList.remove("hidden");
    try {
      const lab = await apiRequest(
        `/api/lab?user_id=${encodeURIComponent(state.activeUserId)}&scalar=${encodeURIComponent(state.scalar)}`
      );
      state.lab = lab;
      renderLabAll();
    } catch (err) {
      showGlobalFeedback(`Gagal memuat Laboratorium Matriks: ${err.message}`, "err");
    } finally {
      $("lab-loading-banner").classList.add("hidden");
    }
  }

  // --- Render Helpers (Tab 1: Pemutar & Rekomendasi) ---

  function renderUserSelector() {
    const select = $("active-user-select");
    if (!state.users.length) {
      select.innerHTML = '<option value="">Belum ada pengguna</option>';
      return;
    }
    select.innerHTML = state.users
      .map(
        (u) =>
          `<option value="${escapeHtml(u.user_id)}" ${u.user_id === state.activeUserId ? "selected" : ""}>${escapeHtml(u.user_id)} - ${escapeHtml(u.user_name)}</option>`
      )
      .join("");
  }

  function renderGenreFilterOptions() {
    const select = $("catalog-genre-filter");
    const current = select.value || "ALL";
    const genres = Array.from(new Set(state.songs.map((s) => s.genre))).sort();
    select.innerHTML =
      '<option value="ALL">Semua Genre</option>' +
      genres
        .map(
          (g) =>
            `<option value="${escapeHtml(g)}" ${g === current ? "selected" : ""}>${escapeHtml(g)}</option>`
        )
        .join("");
  }

  function buildRatingButtonsHtml(songId, currentRating, contextPrefix) {
    const btns = [1, 2, 3, 4, 5].map((num) => {
      const isActive = currentRating !== null && Math.round(Number(currentRating)) === num;
      return `
        <button
          type="button"
          class="rate-btn ${isActive ? "is-active" : ""}"
          data-rate-song="${escapeHtml(songId)}"
          data-rate-val="${num}"
          aria-pressed="${isActive}"
          aria-label="Beri rating ${num} dari 5 untuk lagu ${escapeHtml(songId)}"
        >${num}</button>`;
    });

    const isNone = currentRating === null || currentRating === undefined;
    btns.push(`
      <button
        type="button"
        class="rate-btn is-clear ${isNone ? "is-active" : ""}"
        data-rate-song="${escapeHtml(songId)}"
        data-rate-val="NONE"
        aria-pressed="${isNone}"
        aria-label="Kosongkan rating menjadi None untuk lagu ${escapeHtml(songId)}"
        title="Setel ke None (belum dirating)"
      >-</button>`);

    return btns.join("");
  }

  function renderRecommendations() {
    const rec = state.recommendations;
    if (!rec) return;

    $("rec-user-heading").textContent = `${rec.user.user_id} (${rec.user.user_name})`;
    const w = rec.weights;
    $("rec-weight-pill").textContent =
      `Bobot w = [${formatNum(w.w1_genre, 3)}, ${formatNum(w.w2_rating, 3)}, ${formatNum(w.w3_popularity, 3)}]`;

    const warnBanner = $("spl-warning-banner");
    if (w.using_fallback && w.fallback_note) {
      warnBanner.textContent = w.fallback_note;
      warnBanner.classList.remove("hidden");
    } else {
      warnBanner.classList.add("hidden");
    }

    const container = $("recommendations-container");
    if (!rec.top_3 || rec.top_3.length === 0) {
      container.innerHTML = `
        <div class="surface-card p-6">
          <p class="font-semibold text-ink">Semua lagu pada katalog sudah diberi rating oleh ${escapeHtml(rec.user.user_name)}.</p>
          <p class="text-sm text-ink-2 mt-1">
            Tambahkan lagu baru atau tekan tombol "-" pada salah satu lagu di katalog agar sistem dapat menghitung rekomendasi lagu yang belum dirating.
          </p>
        </div>`;
    } else {
      // Rank #1 spotlight berbeda dari #2 & #3 agar hierarki jelas (R-14)
      const [first, ...rest] = rec.top_3;
      const spotlightHtml = `
        <div class="rec-spotlight">
          <div class="flex flex-wrap items-start justify-between gap-3">
            <div>
              <span class="status-tag status-core">Peringkat #01 · Skor Prediksi ${formatNum(first.predicted_score, 4)} / 5</span>
              <h3 class="font-editorial text-2xl sm:text-3xl font-semibold text-ink mt-2">
                ${escapeHtml(first.title)}
              </h3>
              <p class="text-sm text-ink-2 mt-0.5">
                <span class="font-matrix font-semibold text-ink">${escapeHtml(first.song_id)}</span> · ${escapeHtml(first.artist)} · ${escapeHtml(first.genre)} · Popularitas ${first.popularity}/100
              </p>
            </div>
            <button type="button" class="btn-primary" data-play-song="${escapeHtml(first.song_id)}">
              Putar Simulasi
            </button>
          </div>

          <div class="mt-4 pt-3 rule-t grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <div class="surface-subtle p-2.5">
              <span class="text-ink-2 block">x1 (Kecocokan Genre)</span>
              <strong class="font-matrix text-sm text-ink">${formatNum(first.vector_before[0], 2)}</strong>
              <span class="block text-ink-2 mt-0.5">x w1 = ${formatNum(first.vector_after_scale[0], 4)}</span>
            </div>
            <div class="surface-subtle p-2.5">
              <span class="text-ink-2 block">x2 (Rating Kolaboratif)</span>
              <strong class="font-matrix text-sm text-ink">${formatNum(first.vector_before[1], 2)}</strong>
              <span class="block text-ink-2 mt-0.5">x w2 = ${formatNum(first.vector_after_scale[1], 4)}</span>
            </div>
            <div class="surface-subtle p-2.5">
              <span class="text-ink-2 block">x3 (Popularitas / 20)</span>
              <strong class="font-matrix text-sm text-ink">${formatNum(first.vector_before[2], 2)}</strong>
              <span class="block text-ink-2 mt-0.5">x w3 = ${formatNum(first.vector_after_scale[2], 4)}</span>
            </div>
          </div>

          <p class="font-matrix text-xs text-ink-2 mt-3">
            Transformasi Linier y = T * x: <strong class="text-ink">${escapeHtml(first.formula_trace)}</strong>
          </p>
        </div>`;

      const secondaryHtml = rest
        .map(
          (item) => `
          <div class="rec-secondary flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div class="min-w-0">
              <div class="flex flex-wrap items-center gap-2">
                <span class="font-matrix text-xs font-bold text-accent">#0${item.rank}</span>
                <span class="font-semibold text-base text-ink">${escapeHtml(item.title)}</span>
                <span class="text-xs text-ink-2">${escapeHtml(item.artist)} · ${escapeHtml(item.genre)}</span>
              </div>
              <p class="font-matrix text-xs text-ink-2 mt-1">
                x = [${item.vector_before.map((v) => formatNum(v, 2)).join(", ")}] -> y = <strong class="text-ink">${formatNum(item.predicted_score, 4)}</strong>
              </p>
            </div>
            <div class="flex items-center gap-2 shrink-0">
              <span class="status-tag status-explore font-matrix">${formatNum(item.predicted_score, 3)} / 5</span>
              <button type="button" class="btn-secondary" data-play-song="${escapeHtml(item.song_id)}">
                Putar
              </button>
            </div>
          </div>`
        )
        .join("");

      container.innerHTML = spotlightHtml + secondaryHtml;
    }

    // Ringkasan langkah Core Engine
    const topNeighbors = rec.similarities.slice(0, 3);
    const neighborsHtml = topNeighbors.length
      ? topNeighbors
          .map(
            (n) =>
              `<li><span class="font-matrix font-semibold text-ink">${escapeHtml(n.user_id)} (${escapeHtml(n.user_name)})</span>: cos = <strong class="font-matrix text-ink">${formatNum(n.similarity, 4)}</strong> (irisan ${n.common_count} lagu: ${n.common_song_ids.length ? escapeHtml(n.common_song_ids.join(", ")) : "tidak ada"}, dot = ${formatNum(n.dot_product, 2)})</li>`
          )
          .join("")
      : "<li>Belum ada pengguna pembanding lain.</li>";

    $("core-steps-summary").innerHTML = `
      <div>
        <p class="font-semibold text-ink">1. Ruang Vektor (manual_cosine_similarity pada irisan lagu):</p>
        <ul class="list-disc pl-5 mt-1 space-y-1">${neighborsHtml}</ul>
      </div>
      <div>
        <p class="font-semibold text-ink">2. Bobot Kriteria dari SPL A * w = b (manual_gauss_jordan):</p>
        <p class="font-matrix text-xs mt-1 text-ink">
          Status SPL: ${escapeHtml(w.solution_type)} · w1 (Genre) = ${formatNum(w.w1_genre, 4)}, w2 (Rating/Kolaboratif) = ${formatNum(w.w2_rating, 4)}, w3 (Popularitas) = ${formatNum(w.w3_popularity, 4)}
        </p>
      </div>
      <div>
        <p class="font-semibold text-ink">3. Transformasi Linier y = T * x pada ${rec.all_candidates.length} kandidat lagu belum dirating:</p>
        <p class="text-xs mt-1">
          Setiap kandidat lagu membentuk vektor fitur 3 dimensi x = [x_genre, x_kolaboratif, x_popularitas], lalu dikalikan matriks proyeksi T = [w1, w2, w3] untuk memperoleh skor prediksi dan diurutkan menjadi Top 3.
        </p>
      </div>`;
  }

  function renderUserVectorCard() {
    const rec = state.recommendations;
    if (!rec) return;
    $("vector-user-id").textContent = `${rec.user.user_id} (${rec.user.user_name})`;
    $("vector-rated-summary").textContent = `${rec.rated_count}/${state.songs.length} lagu dirating`;

    const headers = state.songs.map((s) => `<th>${escapeHtml(s.song_id)}</th>`).join("");
    const cells = rec.user_vector
      .map((val) =>
        val === null
          ? '<td class="cell-none">-</td>'
          : `<td class="cell-highlight">${formatNum(val, 1)}</td>`
      )
      .join("");

    $("user-vector-display").innerHTML = `
      <table class="matrix-table" aria-label="Vektor profil rating pengguna terpilih">
        <thead><tr>${headers}</tr></thead>
        <tbody><tr>${cells}</tr></tbody>
      </table>`;
  }

  function renderCatalog() {
    const listEl = $("catalog-list");
    if (!state.songs.length) {
      listEl.innerHTML = `
        <div class="p-6 text-sm text-ink-2">
          Katalog lagu masih kosong. Klik tombol "Tambah Lagu" di atas untuk menambahkan lagu pertama.
        </div>`;
      return;
    }

    const search = ($("catalog-search").value || "").trim().toLowerCase();
    const genreFilter = $("catalog-genre-filter").value || "ALL";
    const statusFilter = $("catalog-status-filter").value || "ALL";
    const uIdx = state.users.findIndex((u) => u.user_id === state.activeUserId);

    const filtered = state.songs
      .map((song, sIdx) => {
        const userRating =
          uIdx >= 0 && state.ratingMatrix[uIdx] ? state.ratingMatrix[uIdx][sIdx] : null;
        return { song, userRating };
      })
      .filter(({ song, userRating }) => {
        if (search) {
          const haystack = `${song.song_id} ${song.title} ${song.artist} ${song.genre}`.toLowerCase();
          if (!haystack.includes(search)) return false;
        }
        if (genreFilter !== "ALL" && song.genre !== genreFilter) return false;
        if (statusFilter === "UNRATED" && userRating !== null) return false;
        if (statusFilter === "RATED" && userRating === null) return false;
        return true;
      });

    if (!filtered.length) {
      listEl.innerHTML = `
        <div class="p-6 text-sm text-ink-2">
          Tidak ada lagu yang cocok dengan filter pencarian saat ini. Ubah kata kunci atau kembalikan filter ke "Semua".
        </div>`;
      return;
    }

    listEl.innerHTML = filtered
      .map(({ song, userRating }) => {
        const isCurrent = state.playingSongId === song.song_id;
        const isPlayingThis = isCurrent && state.isPlaying;
        return `
          <div class="catalog-row ${isCurrent ? "is-playing" : ""}">
            <div>
              <button
                type="button"
                class="btn-secondary"
                style="min-width: 44px; min-height: 44px; padding: 0.25rem;"
                data-play-song="${escapeHtml(song.song_id)}"
                aria-label="${isPlayingThis ? "Jeda" : "Putar"} simulasi lagu ${escapeHtml(song.title)}"
              >
                <span class="font-matrix text-xs">${isPlayingThis ? "II" : ">"}</span>
              </button>
            </div>
            <div class="min-w-0">
              <p class="font-semibold text-sm text-ink truncate">
                <span class="font-matrix text-xs text-accent mr-1.5">${escapeHtml(song.song_id)}</span>${escapeHtml(song.title)}
              </p>
              <p class="text-xs text-ink-2">${escapeHtml(song.artist)} · ${song.year} · ${formatDuration(song.duration_sec)}</p>
            </div>
            <div>
              <span class="status-tag status-explore">${escapeHtml(song.genre)}</span>
            </div>
            <div class="catalog-col-avg font-matrix text-xs text-ink">
              <span class="sm:hidden text-ink-2 mr-1">Rata-rata:</span>
              ${song.avg_rating === null ? "-" : `${formatNum(song.avg_rating, 2)} (${song.rated_count})`}
            </div>
            <div class="catalog-col-pop font-matrix text-xs text-ink">
              <span class="sm:hidden text-ink-2 mr-1">Popularitas:</span>
              ${song.popularity}/100
            </div>
            <div class="rating-group">
              ${buildRatingButtonsHtml(song.song_id, userRating, "row")}
            </div>
          </div>`;
      })
      .join("");
  }

  // --- Render Helpers (Tab 2: Laboratorium Matriks - 7 Materi) ---

  function renderMatrixTable(matrix, rowHeaders, colHeaders, options = {}) {
    const { augmented = false, digits = 3, highlightDiag = false } = options;
    const theadCols = colHeaders
      .map((label, idx) => {
        const dividerClass = augmented && idx === colHeaders.length - 1 ? "cell-augmented-divider" : "";
        return `<th class="${dividerClass}">${escapeHtml(label)}</th>`;
      })
      .join("");

    const bodyRows = matrix
      .map((row, rIdx) => {
        const rowLabel = rowHeaders ? `<th>${escapeHtml(rowHeaders[rIdx])}</th>` : "";
        const cells = row
          .map((val, cIdx) => {
            const dividerClass = augmented && cIdx === row.length - 1 ? "cell-augmented-divider" : "";
            if (val === null || val === undefined) {
              return `<td class="cell-none ${dividerClass}">-</td>`;
            }
            const diagClass = highlightDiag && rIdx === cIdx ? "cell-highlight" : "";
            return `<td class="${diagClass} ${dividerClass}">${formatNum(val, digits)}</td>`;
          })
          .join("");
        return `<tr>${rowLabel}${cells}</tr>`;
      })
      .join("");

    return `
      <table class="matrix-table">
        <thead>
          <tr>${rowHeaders ? "<th></th>" : ""}${theadCols}</tr>
        </thead>
        <tbody>${bodyRows}</tbody>
      </table>`;
  }

  function renderLabAll() {
    const lab = state.lab;
    if (!lab) return;

    const userIds = state.users.map((u) => `${u.user_id} (${u.user_name})`);
    const songIds = state.songs.map((s) => s.song_id);

    // 1. Dasar Matriks
    const dm = lab.dasar_matriks;
    $("lab-order-r").textContent = dm.order_R;
    $("lab-order-rt").textContent = dm.order_RT;
    $("lab-scalar-input").value = String(dm.scalar);

    $("lab-matrix-r").innerHTML = renderMatrixTable(dm.R, userIds, songIds, { digits: 1 });
    $("lab-matrix-rt").innerHTML = renderMatrixTable(dm.R_transpose, songIds, userIds, { digits: 1 });
    $("lab-matrix-scaled").innerHTML = renderMatrixTable(dm.R_scaled, userIds, songIds, { digits: 2 });

    const ops = dm.demo_multiplication;
    $("lab-matrix-ops").innerHTML = `
      <div class="surface-subtle p-3">
        <p class="text-xs font-semibold text-ink mb-2">${escapeHtml(dm.demo_addition.label)}</p>
        <div class="matrix-scroll">
          ${renderMatrixTable(dm.demo_addition.matrix, ["B1", "B2", "B3"], ["K1", "K2", "K3"], { digits: 2 })}
        </div>
      </div>
      <div class="surface-subtle p-3">
        <p class="text-xs font-semibold text-ink mb-2">${escapeHtml(ops.label)}</p>
        <p class="font-matrix text-xs text-ink-2">
          A * w = [${ops.result.map((v) => formatNum(v, 4)).join(", ")}]^T · Target b = [${ops.target_b.map((v) => formatNum(v, 4)).join(", ")}]^T
        </p>
      </div>`;

    // 2. Ruang Vektor
    const rv = lab.ruang_vektor;
    $("lab-vec-user").textContent = `${lab.active_user.user_id} (${lab.active_user.user_name})`;
    const simRows = rv.similarities_for_user
      .map(
        (s) => `
        <tr>
          <td class="text-left font-semibold">${escapeHtml(s.user_id)} (${escapeHtml(s.user_name)})</td>
          <td>${s.common_song_ids.length ? escapeHtml(s.common_song_ids.join(", ")) : "Irisan kosong"}</td>
          <td>${formatNum(s.dot_product, 2)}</td>
          <td>${formatNum(s.norm_u, 4)}</td>
          <td>${formatNum(s.norm_v, 4)}</td>
          <td class="cell-highlight">${formatNum(s.similarity, 6)}</td>
        </tr>`
      )
      .join("");

    $("lab-similarity-detail").innerHTML = `
      <table class="matrix-table">
        <thead>
          <tr>
            <th>Pembanding</th>
            <th>Irisan Lagu (I)</th>
            <th>Dot Product</th>
            <th>||u_I||</th>
            <th>||v_I||</th>
            <th>Cosine Sim.</th>
          </tr>
        </thead>
        <tbody>${simRows}</tbody>
      </table>`;

    const shortUserIds = state.users.map((u) => u.user_id);
    $("lab-similarity-matrix").innerHTML = renderMatrixTable(
      rv.similarity_matrix,
      shortUserIds,
      shortUserIds,
      { digits: 4, highlightDiag: true }
    );

    // 3. SPL & Determinan
    const spl = lab.spl_obe;
    const presetInfo = spl.presets[spl.preset_key];
    $("spl-preset-desc").textContent = presetInfo
      ? `Skenario aktif: ${presetInfo.name}. ${presetInfo.description}`
      : "Skenario aktif: Matriks kustom buatan pengguna.";

    $("spl-input-tbody").innerHTML = [0, 1, 2]
      .map(
        (r) => `
        <tr>
          <td class="p-1 font-matrix text-xs text-ink-2">Pers. ${r + 1}</td>
          ${[0, 1, 2]
            .map(
              (c) => `
              <td class="p-1">
                <label for="spl-a-${r}-${c}" class="sr-only">A baris ${r + 1} kolom ${c + 1}</label>
                <input id="spl-a-${r}-${c}" type="number" step="any" value="${spl.A[r][c]}" class="matrix-cell-input" />
              </td>`
            )
            .join("")}
          <td class="p-1">
            <label for="spl-b-${r}" class="sr-only">Target b baris ${r + 1}</label>
            <input id="spl-b-${r}" type="number" step="any" value="${spl.b[r]}" class="matrix-cell-input" />
          </td>
        </tr>`
      )
      .join("");

    const solTone =
      spl.solution_type === "Solusi Tunggal"
        ? "ok"
        : spl.solution_type === "Tak Hingga Banyak Solusi"
          ? "warn"
          : "err";

    $("spl-solution-box").innerHTML = `
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h4 class="text-sm font-semibold text-ink">Hasil Klasifikasi SPL (A * w = b)</h4>
        <span class="status-tag status-${solTone}">${escapeHtml(spl.solution_type)}</span>
      </div>
      <p class="font-matrix text-xs text-ink">
        rank(A) = ${spl.rank_a} · rank([A|b]) = ${spl.rank_augmented} · jumlah variabel = ${spl.num_variables}
      </p>
      ${
        spl.solution
          ? `<p class="font-matrix text-sm font-bold text-accent">
               w = [w1=${formatNum(spl.solution[0], 4)}, w2=${formatNum(spl.solution[1], 4)}, w3=${formatNum(spl.solution[2], 4)}]^T
             </p>`
          : '<p class="font-matrix text-xs text-ink-2">Solusi tunggal w tidak tersedia pada kondisi singular/inkonsisten.</p>'
      }
      <p class="text-xs text-ink-2">${escapeHtml(spl.interpretation)}</p>`;

    // Determinan 3x3
    const det3 = lab.determinan.detail_3x3;
    $("det-3x3-box").innerHTML = `
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h4 class="text-sm font-semibold text-ink">Determinan A (3x3) · manual_determinant</h4>
        <span class="status-tag ${det3.is_singular ? "status-warn" : "status-ok"}">${escapeHtml(det3.status)}</span>
      </div>
      <p class="font-matrix text-lg font-bold text-ink">det(A) = ${formatNum(det3.determinant, 4)}</p>
      <ul class="font-matrix text-xs text-ink-2 space-y-1">
        ${det3.steps.map((st) => `<li>${escapeHtml(st)}</li>`).join("")}
      </ul>
      <p class="text-xs text-ink-2 pt-1">${escapeHtml(det3.explanation)}</p>`;

    // Determinan sub-matriks 2x2
    const detSubA = lab.determinan.detail_sub_A_2x2;
    $("det-sub-a-box").innerHTML = `
      <div class="flex items-center justify-between gap-2 mb-2">
        <h4 class="font-semibold text-ink">Sub-Matriks 2x2 dari A (manual_determinant)</h4>
        <span class="status-tag ${detSubA.is_singular ? "status-warn" : "status-ok"}">det = ${formatNum(detSubA.determinant, 4)}</span>
      </div>
      <div class="matrix-scroll mb-2">
        ${renderMatrixTable(lab.determinan.sub_A_2x2, ["B1", "B2"], ["K1", "K2"], { digits: 2 })}
      </div>
      <p class="font-matrix text-xs text-ink-2">${escapeHtml(detSubA.steps[detSubA.steps.length - 1] || "")}</p>`;

    const detSubS = lab.determinan.detail_sub_S_2x2;
    $("det-sub-s-box").innerHTML = `
      <div class="flex items-center justify-between gap-2 mb-2">
        <h4 class="font-semibold text-ink">Sub-Matriks 2x2 dari Kemiripan S</h4>
        <span class="status-tag ${detSubS.is_singular ? "status-warn" : "status-ok"}">det = ${formatNum(detSubS.determinant, 4)}</span>
      </div>
      <div class="matrix-scroll mb-2">
        ${renderMatrixTable(lab.determinan.sub_S_2x2, shortUserIds.slice(0, 2), shortUserIds.slice(0, 2), { digits: 4 })}
      </div>
      <p class="font-matrix text-xs text-ink-2">${escapeHtml(detSubS.steps[detSubS.steps.length - 1] || "")}</p>`;

    // 4. OBE Gauss-Jordan Langkah demi Langkah
    $("obe-step-count").textContent = `${Math.max(0, spl.steps.length - 1)} operasi OBE tercatat`;
    const augCols = ["w1", "w2", "w3", "b"];
    const augRows = ["R1", "R2", "R3"];

    $("obe-ref-rref-grid").innerHTML = `
      <div class="surface-subtle p-3">
        <p class="text-xs font-semibold text-ink mb-2">Augmented Awal [A | b]</p>
        <div class="matrix-scroll">${renderMatrixTable(spl.augmented_initial, augRows, augCols, { augmented: true, digits: 3 })}</div>
      </div>
      <div class="surface-subtle p-3">
        <p class="text-xs font-semibold text-ink mb-2">Bentuk Eselon Baris (REF)</p>
        <div class="matrix-scroll">${renderMatrixTable(spl.ref_matrix, augRows, augCols, { augmented: true, digits: 3 })}</div>
      </div>
      <div class="surface-subtle p-3">
        <p class="text-xs font-semibold text-ink mb-2">Eselon Baris Tereduksi (RREF)</p>
        <div class="matrix-scroll">${renderMatrixTable(spl.rref_matrix, augRows, augCols, { augmented: true, digits: 3 })}</div>
      </div>`;

    $("obe-steps-list").innerHTML = spl.steps
      .map(
        (st) => `
        <div class="surface-subtle p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div class="space-y-1 max-w-xl">
            <div class="flex flex-wrap items-center gap-2">
              <span class="font-matrix text-xs font-bold text-accent">Langkah ${st.step}</span>
              <span class="status-tag status-explore">${escapeHtml(st.phase)}</span>
              <span class="text-xs font-semibold text-ink">${escapeHtml(st.operation)}</span>
            </div>
            <p class="font-matrix text-sm font-semibold text-ink">${escapeHtml(st.notation)}</p>
            <p class="text-xs text-ink-2">${escapeHtml(st.description)}</p>
          </div>
          <div class="matrix-scroll lg:w-auto">
            ${renderMatrixTable(st.matrix, augRows, augCols, { augmented: true, digits: 3 })}
          </div>
        </div>`
      )
      .join("");

    // 5. Transformasi Linier
    const lt = lab.transformasi_linier;
    $("lt-matrices-display").innerHTML = `
      <div class="surface-subtle p-4">
        <p class="text-xs font-semibold text-ink mb-2">Matriks Skala Diagonal T_scale (3x3: R^3 -> R^3)</p>
        <div class="matrix-scroll">
          ${renderMatrixTable(lt.T_scale, ["x1'", "x2'", "x3'"], ["x1", "x2", "x3"], { digits: 4, highlightDiag: true })}
        </div>
      </div>
      <div class="surface-subtle p-4">
        <p class="text-xs font-semibold text-ink mb-2">Matriks Proyeksi Bobot T_proj (1x3: R^3 -> R^1)</p>
        <div class="matrix-scroll">
          ${renderMatrixTable(lt.T_projection, ["y"], ["w1", "w2", "w3"], { digits: 4 })}
        </div>
        <p class="text-xs text-ink-2 mt-2">
          Mengalikan vektor fitur mentah x = [genre, kolaboratif, popularitas]^T menjadi skor prediksi skalar y.
        </p>
      </div>`;

    if (!lt.items || !lt.items.length) {
      $("lt-comparison-table").innerHTML = `
        <p class="text-sm text-ink-2 p-3 surface-subtle">
          User aktif telah memberi rating ke semua lagu, sehingga tidak ada kandidat lagu belum dirating untuk ditransformasi.
        </p>`;
    } else {
      const ltRows = lt.items
        .map(
          (item) => `
          <tr>
            <td class="text-left font-semibold">${escapeHtml(item.song_id)} · ${escapeHtml(item.title)}</td>
            <td>[${item.vector_before.map((v) => formatNum(v, 2)).join(", ")}]</td>
            <td>[${item.vector_after_scale.map((v) => formatNum(v, 4)).join(", ")}]</td>
            <td class="cell-highlight">${formatNum(item.predicted_score, 4)}</td>
          </tr>`
        )
        .join("");

      $("lt-comparison-table").innerHTML = `
        <table class="matrix-table">
          <thead>
            <tr>
              <th>Kandidat Lagu</th>
              <th>Sebelum Transformasi (x)</th>
              <th>Sesudah T_scale * x</th>
              <th>Skor Akhir y = T_proj * x</th>
            </tr>
          </thead>
          <tbody>${ltRows}</tbody>
        </table>`;
    }

    // 7. Nilai & Vektor Eigen + Tabel Verifikasi Numerik S * v ≈ lambda * v
    const eig = lab.eigen;
    $("eigen-explanation").textContent = eig.explanation;
    $("eigen-overall-badge").innerHTML = eig.all_verified
      ? `<span class="status-tag status-ok">Semua ${eig.pairs.length} Pasangan Terverifikasi (tol &lt; ${eig.tolerance})</span>`
      : '<span class="status-tag status-err">Ada Pasangan Melebihi Toleransi</span>';

    const eigRows = eig.pairs
      .map(
        (p) => `
        <tr>
          <td class="font-bold">#${p.index}</td>
          <td class="cell-highlight">${formatNum(p.eigenvalue, 6)}</td>
          <td class="text-left">[${p.eigenvector.map((v) => formatNum(v, 4)).join(", ")}]</td>
          <td class="text-left">[${p.S_times_v.map((v) => formatNum(v, 4)).join(", ")}]</td>
          <td class="text-left">[${p.lambda_times_v.map((v) => formatNum(v, 4)).join(", ")}]</td>
          <td>${p.l2_error.toExponential(2)}</td>
          <td>
            <span class="status-tag ${p.verified ? "status-ok" : "status-err"}">
              ${p.verified ? "Valid (S*v ≈ λ*v)" : "Gagal"}
            </span>
          </td>
        </tr>`
      )
      .join("");

    $("eigen-verification-table").innerHTML = `
      <table class="matrix-table">
        <thead>
          <tr>
            <th>No</th>
            <th>Eigenvalue (λ)</th>
            <th>Eigenvector (v)</th>
            <th>Manual S * v</th>
            <th>Manual λ * v</th>
            <th>Galat ||S*v - λ*v||₂</th>
            <th>Verifikasi</th>
          </tr>
        </thead>
        <tbody>${eigRows}</tbody>
      </table>`;
  }

  // --- Mutations (Rating, Add User, Add Song, SPL, CSV Import, Reset) ---

  async function handleRateClick(songId, rawVal) {
    if (!state.activeUserId) return;
    const ratingVal = rawVal === "NONE" ? null : Number(rawVal);
    try {
      const res = await apiRequest("/api/rate", {
        method: "POST",
        body: JSON.stringify({
          user_id: state.activeUserId,
          song_id: songId,
          rating: ratingVal,
        }),
      });
      state.users = res.state.users;
      state.songs = res.state.songs;
      state.ratingMatrix = res.state.rating_matrix;
      state.recommendations = res.recommendations;

      renderDeck();
      renderCatalog();
      renderRecommendations();
      renderUserVectorCard();
      showGlobalFeedback(res.message, "ok");

      if (state.activeTab === "lab") {
        await loadLabData();
      }
    } catch (err) {
      showGlobalFeedback(`Gagal menyimpan rating: ${err.message}`, "err");
    }
  }

  async function applySplPreset(presetKey) {
    try {
      const res = await apiRequest("/api/spl", {
        method: "POST",
        body: JSON.stringify({ preset: presetKey }),
      });
      state.lab = res.lab;
      renderLabAll();
      await loadRecommendations();
      showGlobalFeedback(`Skenario SPL berhasil diubah ke: ${res.lab.spl_obe.presets[presetKey].name}.`, "ok");
    } catch (err) {
      showGlobalFeedback(`Gagal mengubah skenario SPL: ${err.message}`, "err");
    }
  }

  async function handleCustomSplSubmit(evt) {
    evt.preventDefault();
    const A = [0, 1, 2].map((r) =>
      [0, 1, 2].map((c) => Number($(`spl-a-${r}-${c}`).value))
    );
    const b = [0, 1, 2].map((r) => Number($(`spl-b-${r}`).value));

    if (A.flat().some(Number.isNaN) || b.some(Number.isNaN)) {
      showGlobalFeedback("Semua sel matriks A dan target b harus berisi angka valid.", "err");
      return;
    }

    try {
      const res = await apiRequest("/api/spl", {
        method: "POST",
        body: JSON.stringify({ A, b }),
      });
      state.lab = res.lab;
      renderLabAll();
      await loadRecommendations();
      showGlobalFeedback("SPL kustom dan determinan berhasil dihitung ulang.", "ok");
    } catch (err) {
      showGlobalFeedback(`Gagal menghitung SPL: ${err.message}`, "err");
    }
  }

  // --- Event Wiring ---

  function bindEvents() {
    // Theme toggles
    $("theme-toggle-desktop").addEventListener("click", toggleTheme);
    $("theme-toggle-mobile").addEventListener("click", toggleTheme);

    // Tab navigation
    $("tab-btn-player").addEventListener("click", () => switchTab("player"));
    $("tab-btn-lab").addEventListener("click", () => switchTab("lab"));

    // User profile switch
    $("active-user-select").addEventListener("change", async (evt) => {
      state.activeUserId = evt.target.value;
      clearGlobalFeedback();
      renderDeck();
      renderCatalog();
      await loadRecommendations();
      if (state.activeTab === "lab") {
        await loadLabData();
      }
    });

    // Studio Preview Deck controls
    $("btn-deck-play").addEventListener("click", toggleDeckPlayback);
    $("btn-deck-prev").addEventListener("click", () => stepDeckSong(-1));
    $("btn-deck-next").addEventListener("click", () => stepDeckSong(1));
    $("deck-seek").addEventListener("input", (evt) => {
      state.currentTimeSec = Number(evt.target.value) || 0;
      $("deck-time-current").textContent = formatDuration(state.currentTimeSec);
    });
    $("btn-audio-toggle").addEventListener("click", () => {
      state.audioEnabled = !state.audioEnabled;
      const btn = $("btn-audio-toggle");
      btn.setAttribute("aria-pressed", String(state.audioEnabled));
      btn.textContent = state.audioEnabled ? "Nada Preview: Aktif" : "Nada Preview: Mati";
      if (state.audioEnabled && state.isPlaying) {
        const song = getActiveSong();
        if (song) playSubtleStudioChord(song.genre);
      }
    });

    // Event delegation for play & rating buttons
    document.addEventListener("click", (evt) => {
      const playBtn = evt.target.closest("[data-play-song]");
      if (playBtn) {
        const sid = playBtn.getAttribute("data-play-song");
        if (sid === state.playingSongId && state.isPlaying) {
          stopPlaybackTimer();
          renderDeck();
          renderCatalog();
        } else {
          selectSongForDeck(sid, true);
        }
        return;
      }

      const rateBtn = evt.target.closest("[data-rate-song]");
      if (rateBtn) {
        const sid = rateBtn.getAttribute("data-rate-song");
        const val = rateBtn.getAttribute("data-rate-val");
        handleRateClick(sid, val);
        return;
      }

      const closeBtn = evt.target.closest("[data-close-modal]");
      if (closeBtn) {
        closeModal(closeBtn.getAttribute("data-close-modal"));
      }
    });

    // Close modals on backdrop click & Escape key
    document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
      backdrop.addEventListener("click", (evt) => {
        if (evt.target === backdrop) closeAllModals();
      });
    });

    document.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape") closeAllModals();
    });

    // Catalog filters
    $("catalog-search").addEventListener("input", renderCatalog);
    $("catalog-genre-filter").addEventListener("change", renderCatalog);
    $("catalog-status-filter").addEventListener("change", renderCatalog);

    // Modal triggers
    $("btn-open-add-user").addEventListener("click", (evt) => {
      $("error-add-user").classList.add("hidden");
      $("input-new-user-name").value = "";
      openModal("modal-add-user", evt.currentTarget);
    });

    $("btn-open-add-song").addEventListener("click", (evt) => {
      $("error-add-song").classList.add("hidden");
      $("form-add-song").reset();
      openModal("modal-add-song", evt.currentTarget);
    });

    $("btn-open-import-csv").addEventListener("click", (evt) => {
      $("error-import-csv").classList.add("hidden");
      $("input-csv-file").value = "";
      openModal("modal-import-csv", evt.currentTarget);
    });

    // File picker fills CSV textarea
    $("input-csv-file").addEventListener("change", (evt) => {
      const file = evt.target.files && evt.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        $("input-csv-text").value = String(reader.result || "");
      };
      reader.readAsText(file, "utf-8");
    });

    // Submit: Add User
    $("form-add-user").addEventListener("submit", async (evt) => {
      evt.preventDefault();
      const errBox = $("error-add-user");
      errBox.classList.add("hidden");
      const name = $("input-new-user-name").value.trim();
      if (!name) {
        errBox.textContent = "Nama pengguna wajib diisi.";
        errBox.classList.remove("hidden");
        return;
      }
      try {
        const res = await apiRequest("/api/users", {
          method: "POST",
          body: JSON.stringify({ user_name: name }),
        });
        closeModal("modal-add-user");
        await loadInitialState(res.user.user_id);
        showGlobalFeedback(`Pengguna ${res.user.user_id} (${res.user.user_name}) ditambahkan dengan semua rating awal None (-).`, "ok");
      } catch (err) {
        errBox.textContent = err.message;
        errBox.classList.remove("hidden");
      }
    });

    // Submit: Add Song
    $("form-add-song").addEventListener("submit", async (evt) => {
      evt.preventDefault();
      const errBox = $("error-add-song");
      errBox.classList.add("hidden");
      const payload = {
        title: $("input-song-title").value.trim(),
        artist: $("input-song-artist").value.trim(),
        genre: $("input-song-genre").value.trim(),
        popularity: Number($("input-song-pop").value),
        duration_sec: Number($("input-song-dur").value),
        year: Number($("input-song-year").value),
      };
      try {
        const res = await apiRequest("/api/songs", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        closeModal("modal-add-song");
        await loadInitialState(state.activeUserId);
        showGlobalFeedback(`Lagu ${res.song.song_id} (${res.song.title}) ditambahkan ke katalog dan matriks R.`, "ok");
      } catch (err) {
        errBox.textContent = err.message;
        errBox.classList.remove("hidden");
      }
    });

    // Submit: Import CSV
    $("form-import-csv").addEventListener("submit", async (evt) => {
      evt.preventDefault();
      const errBox = $("error-import-csv");
      errBox.classList.add("hidden");
      const csvText = $("input-csv-text").value.trim();
      if (!csvText) {
        errBox.textContent = "Pilih file CSV atau tempel isi CSV terlebih dahulu.";
        errBox.classList.remove("hidden");
        return;
      }
      try {
        const res = await apiRequest("/api/import/ratings", {
          method: "POST",
          body: JSON.stringify({ csv_text: csvText }),
        });
        closeModal("modal-import-csv");
        await loadInitialState();
        showGlobalFeedback(res.message, "ok");
      } catch (err) {
        errBox.textContent = err.message;
        errBox.classList.remove("hidden");
      }
    });

    // Reset Dataset
    $("btn-reset-data").addEventListener("click", async () => {
      try {
        const res = await apiRequest("/api/reset", { method: "POST" });
        stopPlaybackTimer();
        await loadInitialState("U01");
        showGlobalFeedback(res.message, "ok");
      } catch (err) {
        showGlobalFeedback(`Gagal mereset dataset: ${err.message}`, "err");
      }
    });

    // Lab controls: Scalar & SPL Presets & Custom SPL
    $("btn-apply-scalar").addEventListener("click", async () => {
      const val = Number($("lab-scalar-input").value);
      if (Number.isNaN(val) || val < -10 || val > 10) {
        showGlobalFeedback("Nilai skalar k harus berada di antara -10 hingga 10.", "err");
        return;
      }
      state.scalar = val;
      await loadLabData();
      showGlobalFeedback(`Perkalian skalar ${val} * R berhasil diperbarui.`, "ok");
    });

    $("btn-preset-normal").addEventListener("click", () => applySplPreset("normal"));
    $("btn-preset-singular-inf").addEventListener("click", () => applySplPreset("singular_infinite"));
    $("btn-preset-singular-none").addEventListener("click", () => applySplPreset("singular_none"));
    $("spl-editor-form").addEventListener("submit", handleCustomSplSubmit);
  }

  // --- Bootstrap ---

  document.addEventListener("DOMContentLoaded", () => {
    let savedTheme = "light";
    try {
      savedTheme = localStorage.getItem("sonora-theme") || "light";
    } catch (_err) {
      savedTheme = "light";
    }
    applyTheme(savedTheme);
    bindEvents();
    loadInitialState();
  });
})();
