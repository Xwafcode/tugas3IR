const METHOD_META = {
  semantic: { label: "Semantic Search", scoreLabel: "Cosine Similarity", digits: 4 },
  hybrid: { label: "Hybrid RRF", scoreLabel: "Skor RRF", digits: 5 },
  bm25: { label: "BM25", scoreLabel: "Skor BM25", digits: 4 },
  tfidf: { label: "TF-IDF (VSM)", scoreLabel: "Cosine Similarity", digits: 4 },
};

const state = {
  view: "search",
  method: "semantic",
  topK: 5,
  query: "lomba karya ilmiah dan riset pelajar sekolah",
  searchCount: 0,
  evalSubset: "all",
  evalCache: null,
  metaCache: null,
};

const els = {
  form: document.getElementById("search-form"),
  input: document.getElementById("query-input"),
  error: document.getElementById("input-error"),
  chips: document.getElementById("quick-chips"),
  topk: document.getElementById("topk-select"),
  resultsMeta: document.getElementById("results-meta"),
  resultsList: document.getElementById("results-list"),
  compareMeta: document.getElementById("compare-meta"),
  compareGrid: document.getElementById("compare-grid"),
  evalBars: document.getElementById("eval-bars"),
  evalBody: document.getElementById("eval-tbody"),
  specs: document.getElementById("system-specs"),
  streakPill: document.getElementById("session-counter"),
  streakCount: document.getElementById("streak-count"),
  scene: document.getElementById("duolingo-scene"),
  panels: {
    search: document.getElementById("view-search"),
    compare: document.getElementById("view-compare"),
    eval: document.getElementById("view-eval"),
  },
};

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function highlightTerms(snippet, query) {
  let safe = escapeHtml(snippet);
  const terms = [...new Set(
    String(query)
      .toLowerCase()
      .split(/\s+/)
      .map((t) => t.replace(/[^\p{L}\p{N}]/gu, ""))
      .filter((t) => t.length >= 4)
  )];
  terms.sort((a, b) => b.length - a.length);
  for (const term of terms.slice(0, 6)) {
    const escaped = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const regex = new RegExp(`(${escaped})`, "gi");
    safe = safe.replace(regex, "<mark>$1</mark>");
  }
  return safe;
}

function bumpCounter() {
  state.searchCount += 1;
  els.streakCount.textContent = String(state.searchCount);
  els.streakPill.classList.remove("is-pop");
  void els.streakPill.offsetWidth;
  els.streakPill.classList.add("is-pop");
}

function pulseScene() {
  if (!els.scene) return;
  els.scene.classList.remove("is-scanning");
  void els.scene.offsetWidth;
  els.scene.classList.add("is-scanning");
}

function renderSkeletons(container, count = 3) {
  const items = [];
  for (let i = 0; i < count; i += 1) {
    items.push(
      `<div class="skeleton-card" aria-hidden="true">
        <div class="sk-line sk-title"></div>
        <div class="sk-line sk-bar"></div>
        <div class="sk-line"></div>
        <div class="sk-line sk-short"></div>
      </div>`
    );
  }
  container.innerHTML = items.join("");
}

function renderEmpty(container, title, body) {
  container.innerHTML = `
    <div class="empty-state">
      <h3>${escapeHtml(title)}</h3>
      <p>${escapeHtml(body)}</p>
    </div>
  `;
}

function syncActiveChip(query) {
  const normalized = query.trim().toLowerCase();
  els.chips.querySelectorAll(".chip-btn").forEach((btn) => {
    const match = btn.dataset.query.trim().toLowerCase() === normalized;
    btn.classList.toggle("is-active", match);
  });
}

function switchView(nextView) {
  state.view = nextView;
  document.querySelectorAll(".nav-tab").forEach((tab) => {
    tab.classList.toggle("is-active", tab.dataset.view === nextView);
  });
  Object.entries(els.panels).forEach(([key, panel]) => {
    const active = key === nextView;
    panel.hidden = !active;
    panel.classList.toggle("is-active", active);
  });
  if (nextView === "compare" && state.query) {
    runCompare(state.query);
  } else if (nextView === "eval") {
    loadAndRenderEval();
  }
}

async function loadMeta() {
  const res = await fetch("/api/meta");
  const data = await res.json();
  state.metaCache = data;
  els.chips.innerHTML = (data.sample_queries || [])
    .map(
      (q) =>
        `<button type="button" class="chip-btn" data-query="${escapeHtml(q.query)}">${escapeHtml(q.label)}</button>`
    )
    .join("");
  syncActiveChip(state.query);
  els.chips.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.dataset.query;
      els.input.value = q;
      els.error.hidden = true;
      state.query = q;
      syncActiveChip(q);
      if (state.view === "eval") {
        switchView("search");
      }
      runActiveQuery(true);
    });
  });

  els.specs.innerHTML = [
    { val: data.num_docs, key: "Dokumen Wikipedia bersih" },
    { val: data.embedding_dim, key: "Dimensi vektor embedding" },
    { val: data.max_seq_length, key: "Batas token model" },
    { val: data.vocab_size, key: "Kosakata inverted index" },
  ]
    .map(
      (s) =>
        `<div class="spec-tile"><div class="spec-val">${escapeHtml(s.val)}</div><div class="spec-key">${escapeHtml(s.key)}</div></div>`
    )
    .join("");
}

async function runSearch(query, shouldBump = true) {
  const meta = METHOD_META[state.method] || METHOD_META.semantic;
  renderSkeletons(els.resultsList, Math.min(3, state.topK));
  els.resultsMeta.textContent = `Mencari ${state.topK} dokumen teratas dengan ${meta.label}...`;

  try {
    const params = new URLSearchParams({
      q: query,
      method: state.method,
      top_k: String(state.topK),
    });
    const res = await fetch(`/api/search?${params.toString()}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      els.resultsMeta.textContent = "";
      renderEmpty(els.resultsList, "Pencarian belum dapat dijalankan", err.error || "Periksa kembali kata kunci yang dimasukkan.");
      return;
    }
    const data = await res.json();
    if (!data.results || data.results.length === 0) {
      els.resultsMeta.textContent = `0 hasil dalam ${data.latency_ms} ms.`;
      renderEmpty(
        els.resultsList,
        "Tidak ada dokumen yang cocok",
        "Coba gunakan kalimat yang lebih umum atau pilih salah satu contoh pertanyaan di atas."
      );
      return;
    }

  if (shouldBump) {
    bumpCounter();
  }
  pulseScene();

    els.resultsMeta.textContent = `Menampilkan ${data.count} hasil teratas (${meta.label}) dalam ${data.latency_ms} ms untuk "${data.query}".`;
    els.resultsList.innerHTML = data.results
      .map((item, idx) => {
        const rank = idx + 1;
        const scoreStr = Number(item.score).toFixed(meta.digits);
        const scale = Math.max(0.04, Math.min(1, Number(item.norm_score ?? 0.5))).toFixed(3);
        const detail =
          data.method === "hybrid"
            ? `<span class="hybrid-detail">Peringkat BM25: ${escapeHtml(item.bm25_rank)} (${Number(item.bm25_score).toFixed(3)}) | Peringkat Semantik: ${escapeHtml(item.semantic_rank)} (${Number(item.semantic_score).toFixed(3)})</span>`
            : `<span class="hybrid-detail">Metode: ${escapeHtml(meta.label)}</span>`;
        return `
          <article class="result-card" style="--i:${idx}">
            <div class="card-top">
              <div class="card-title-wrap">
                <span class="rank-badge ${rank === 1 ? "is-top" : ""}">${rank}</span>
                <div>
                  <h3 class="card-title">${escapeHtml(item.title)}</h3>
                  <span class="doc-id-tag">${escapeHtml(item.doc_id)}</span>
                </div>
              </div>
              <div class="score-box">
                <span class="score-value">${scoreStr}</span>
                <span class="score-caption">${escapeHtml(meta.scoreLabel)}</span>
              </div>
            </div>
            <div class="score-track" aria-hidden="true">
              <div class="score-fill" style="--scale:${scale};--i:${idx}"></div>
            </div>
            <p class="card-snippet">${highlightTerms(item.snippet, data.query)}</p>
            <div class="card-footer">
              ${detail}
              <a class="source-link" href="${escapeHtml(item.url)}" target="_blank" rel="noopener noreferrer">Buka sumber Wikipedia</a>
            </div>
          </article>
        `;
      })
      .join("");
  } catch (err) {
    els.resultsMeta.textContent = "";
    renderEmpty(els.resultsList, "Koneksi ke server lokal terputus", "Pastikan server web_app.py sedang berjalan, lalu coba lagi.");
  }
}

async function runCompare(query, shouldBump = false) {
  renderSkeletons(els.compareGrid, 2);
  els.compareMeta.textContent = `Membandingkan empat metode untuk "${query}"...`;
  try {
    const params = new URLSearchParams({ q: query, top_k: String(Math.min(5, state.topK)) });
    const res = await fetch(`/api/compare?${params.toString()}`);
    if (!res.ok) {
      els.compareMeta.textContent = "";
      renderEmpty(els.compareGrid, "Perbandingan gagal dimuat", "Coba periksa kembali kata kunci pencarian.");
      return;
    }
    const data = await res.json();
  if (shouldBump) {
    bumpCounter();
  }
  pulseScene();
    els.compareMeta.textContent = `Selesai membandingkan 4 metode dalam ${data.latency_ms} ms untuk "${data.query}".`;
    const order = ["semantic", "hybrid", "bm25", "tfidf"];
    els.compareGrid.innerHTML = order
      .map((m, colIdx) => {
        const meta = METHOD_META[m];
        const items = data.methods[m] || [];
        const rowsHtml = items
          .map((item, idx) => {
            const count = data.overlap_counts[item.doc_id] || 1;
            const agree = count > 1 ? `<span class="agree-tag">Muncul di ${count}/4 metode</span>` : "";
            return `
              <div class="compare-item">
                <div class="compare-item-top">
                  <div class="compare-item-title">${idx + 1}. ${escapeHtml(item.title)}</div>
                  <span class="compare-item-score">${Number(item.score).toFixed(meta.digits)}</span>
                </div>
                <div class="compare-item-meta">
                  <span>${escapeHtml(item.doc_id)}</span>
                  ${agree}
                </div>
              </div>
            `;
          })
          .join("");
        return `
          <div class="compare-col" style="--i:${colIdx}">
            <div class="compare-col-head">
              <h3 class="compare-col-title">${escapeHtml(meta.label)}</h3>
              <span class="doc-id-tag">${escapeHtml(meta.scoreLabel)}</span>
            </div>
            ${rowsHtml || "<p>Tidak ada hasil.</p>"}
          </div>
        `;
      })
      .join("");
  } catch (err) {
    els.compareMeta.textContent = "";
    renderEmpty(els.compareGrid, "Koneksi ke server lokal terputus", "Pastikan server web_app.py sedang berjalan.");
  }
}

async function loadAndRenderEval() {
  if (!state.evalCache) {
    const res = await fetch("/api/eval");
    state.evalCache = await res.json();
  }
  const rows = state.evalCache[state.evalSubset] || [];
  const cols = ["precision@5", "recall@5", "mrr@5", "map@5", "recall@10", "map@10"];
  const best = {};
  cols.forEach((c) => {
    best[c] = Math.max(...rows.map((r) => Number(r[c] ?? 0)));
  });

  els.evalBars.innerHTML = rows
    .map((r, idx) => {
      const meta = METHOD_META[r.method] || { label: r.method };
      return `
        <div class="eval-bar-card" style="--i:${idx}">
          <div class="eval-bar-head">
            <span>${escapeHtml(meta.label)}</span>
          </div>
          <div class="eval-metric-row">
            <span>MAP@5</span>
            <div class="score-track"><div class="score-fill" style="--scale:${Math.max(0.03, r["map@5"])};--i:${idx}"></div></div>
            <span>${Number(r["map@5"]).toFixed(4)}</span>
          </div>
          <div class="eval-metric-row">
            <span>Recall@5</span>
            <div class="score-track"><div class="score-fill" style="--scale:${Math.max(0.03, r["recall@5"])};--i:${idx}"></div></div>
            <span>${Number(r["recall@5"]).toFixed(4)}</span>
          </div>
          <div class="eval-metric-row">
            <span>Recall@10</span>
            <div class="score-track"><div class="score-fill" style="--scale:${Math.max(0.03, r["recall@10"])};--i:${idx}"></div></div>
            <span>${Number(r["recall@10"]).toFixed(4)}</span>
          </div>
        </div>
      `;
    })
    .join("");

  els.evalBody.innerHTML = rows
    .map((r) => {
      const meta = METHOD_META[r.method] || { label: r.method };
      const cells = cols
        .map((c) => {
          const val = Number(r[c] ?? 0);
          const isBest = Math.abs(val - best[c]) < 1e-9;
          return `<td class="num ${isBest ? "is-best" : ""}">${val.toFixed(4)}</td>`;
        })
        .join("");
      return `<tr><td><strong>${escapeHtml(meta.label)}</strong></td>${cells}</tr>`;
    })
    .join("");
}

function runActiveQuery(shouldBump = true) {
  const q = els.input.value.trim();
  if (!q) {
    els.error.hidden = false;
    els.input.focus();
    return;
  }
  els.error.hidden = true;
  state.query = q;
  syncActiveChip(q);
  if (state.view === "compare") {
    runCompare(q, shouldBump);
  } else {
    if (state.view === "eval") {
      switchView("search");
    }
    runSearch(q, shouldBump);
  }
}

document.querySelectorAll(".nav-tab").forEach((tab) => {
  tab.addEventListener("click", () => switchView(tab.dataset.view));
});

document.querySelectorAll("[data-method]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.method = btn.dataset.method;
    document.querySelectorAll("[data-method]").forEach((b) => {
      const selected = b.dataset.method === state.method;
      b.classList.toggle("is-selected", selected);
      b.setAttribute("aria-selected", String(selected));
    });
    if (state.query) {
      runSearch(state.query, true);
    }
  });
});

document.querySelectorAll("[data-subset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.evalSubset = btn.dataset.subset;
    document.querySelectorAll("[data-subset]").forEach((b) => {
      const selected = b.dataset.subset === state.evalSubset;
      b.classList.toggle("is-selected", selected);
      b.setAttribute("aria-selected", String(selected));
    });
    loadAndRenderEval();
  });
});

els.topk.addEventListener("change", () => {
  state.topK = Number(els.topk.value) || 5;
  if (state.query) {
    runActiveQuery(false);
  }
});

els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  runActiveQuery(true);
});

document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== els.input) {
    e.preventDefault();
    els.input.focus();
  }
});

(async function init() {
  await loadMeta();
  runSearch(state.query, false);
})();
