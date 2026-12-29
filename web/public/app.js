const SAMPLES = {
  english: {
    corpus: [
      "The quick brown fox jumps over the lazy dog near the river bank.",
      "Byte pair encoding merges the most frequent adjacent symbol pairs repeatedly.",
      "Language models learn statistical patterns from large collections of text.",
      "Subword tokenization balances vocabulary size against sequence length.",
      "Small language models train efficiently on modest hardware for learning.",
    ].join("\n"),
    text: "Subword tokenization merges frequent pairs quickly.",
    merges: 80,
  },
  arabic: {
    corpus: [
      "اللغة العربية من أقدم اللغات وأكثرها انتشاراً في العالم.",
      "تتعلم النماذج اللغوية الأنماط الإحصائية من مجموعات كبيرة من النصوص.",
      "يقوم ترميز أزواج البايتات بدمج أكثر أزواج الرموز تكراراً لتكوين وحدات فرعية.",
      "تعتمد المحولات على آليات الانتباه الذاتي لفهم العلاقات بين الكلمات.",
    ].join("\n"),
    text: "النماذج اللغوية تتعلم من النصوص العربية.",
    merges: 60,
  },
  ngram: {
    corpus: [
      "the quick brown fox jumps over the lazy dog",
      "the quick red fox runs past the quiet river",
      "the lazy dog sleeps under the warm sun",
      "the small language model predicts the next token",
      "the small language model learns from the training text",
      "the quick brown dog runs over the green hill",
    ].join("\n"),
    prompt: "the quick",
    n: 3,
    count: 20,
  },
};

let allCourses = [];

function qs(id) {
  return document.getElementById(id);
}

function setDirection(language) {
  const dir = language === "arabic" ? "rtl" : "ltr";
  qs("bpe-corpus").setAttribute("dir", dir);
  qs("bpe-text").setAttribute("dir", dir);
  qs("bpe-decoded").setAttribute("dir", dir);
}

function applyBpeSample(language) {
  const sample = SAMPLES[language];
  qs("bpe-language").value = language;
  qs("bpe-corpus").value = sample.corpus;
  qs("bpe-text").value = sample.text;
  qs("bpe-merges").value = String(sample.merges);
  setDirection(language);
}

function applyNgramSample() {
  qs("ngram-corpus").value = SAMPLES.ngram.corpus;
  qs("ngram-prompt").value = SAMPLES.ngram.prompt;
  qs("ngram-n").value = String(SAMPLES.ngram.n);
  qs("ngram-count").value = String(SAMPLES.ngram.count);
  qs("ngram-mode").value = "random";
  qs("ngram-seed").value = "42";
}

function showError(elementId, message) {
  const el = qs(elementId);
  if (!message) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.textContent = message;
  el.hidden = false;
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    panel.classList.toggle("is-active", panel.id === `panel-${tabName}`);
  });
}

async function checkHealth() {
  const badge = qs("api-status");
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    badge.textContent = `API ready · Python ${data.python_version}`;
    badge.classList.add("is-ok");
  } catch (err) {
    badge.textContent = `API unavailable (${err.message})`;
    badge.classList.add("is-err");
  }
}

async function runBpe(event) {
  if (event) event.preventDefault();
  showError("bpe-error", "");
  const btn = qs("bpe-run");
  btn.disabled = true;
  btn.textContent = "Running…";

  const language = qs("bpe-language").value;
  setDirection(language);

  try {
    const res = await fetch("/api/bpe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        language,
        corpus: qs("bpe-corpus").value,
        text: qs("bpe-text").value,
        num_merges: Number(qs("bpe-merges").value),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    qs("bpe-metric-merges").textContent = String(data.learned_merges);
    qs("bpe-metric-vocab").textContent = String(data.vocabulary_size);
    qs("bpe-metric-time").textContent = `${data.timing_ms.total.toFixed(1)} ms`;
    qs("bpe-decoded").textContent = data.decoded;

    const tokensContainer = qs("bpe-tokens");
    tokensContainer.textContent = "";
    data.tokens.forEach((item) => {
      const chip = document.createElement("span");
      chip.className = "token-chip";
      const label = document.createElement("span");
      label.textContent = item.token;
      const id = document.createElement("span");
      id.className = "tok-id";
      id.textContent = String(item.id);
      chip.append(label, id);
      tokensContainer.appendChild(chip);
    });

    const mergesContainer = qs("bpe-merges-list");
    mergesContainer.textContent = "";
    if (!data.merges_preview.length) {
      const hint = document.createElement("span");
      hint.className = "empty-hint";
      hint.textContent = "No merges learned (num_merges = 0).";
      mergesContainer.appendChild(hint);
    } else {
      data.merges_preview.forEach((pair) => {
        const pill = document.createElement("span");
        pill.className = "merge-pill";
        pill.textContent = `${pair[0]} + ${pair[1]}`;
        mergesContainer.appendChild(pill);
      });
    }
  } catch (err) {
    showError("bpe-error", err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run BPE";
  }
}

async function runNgram(event) {
  if (event) event.preventDefault();
  showError("ngram-error", "");
  const btn = qs("ngram-run");
  btn.disabled = true;
  btn.textContent = "Generating…";

  const seedRaw = qs("ngram-seed").value.trim();

  try {
    const res = await fetch("/api/ngram", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        corpus: qs("ngram-corpus").value,
        prompt: qs("ngram-prompt").value,
        n: Number(qs("ngram-n").value),
        num_tokens: Number(qs("ngram-count").value),
        sampling_mode: qs("ngram-mode").value,
        seed: seedRaw === "" ? null : Number(seedRaw),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    qs("ngram-metric-contexts").textContent = String(data.context_count);
    qs("ngram-metric-train").textContent = `${data.timing_ms.train.toFixed(1)} ms`;
    qs("ngram-metric-gen").textContent = `${data.timing_ms.generate.toFixed(1)} ms`;
    qs("ngram-output").textContent = data.generated;

    const warn = qs("ngram-warning");
    if (data.warning) {
      warn.textContent = data.warning;
      warn.hidden = false;
    } else {
      warn.hidden = true;
      warn.textContent = "";
    }

    const probsContainer = qs("ngram-probs");
    probsContainer.textContent = "";
    if (!data.next_token_distribution.length) {
      const hint = document.createElement("span");
      hint.className = "empty-hint";
      hint.textContent = "No continuation seen for this exact prompt context.";
      probsContainer.appendChild(hint);
    } else {
      data.next_token_distribution.forEach((entry) => {
        const row = document.createElement("div");
        row.className = "prob-row";

        const tok = document.createElement("span");
        tok.className = "prob-token";
        tok.textContent = entry.token;

        const track = document.createElement("div");
        track.className = "prob-track";
        const fill = document.createElement("div");
        fill.className = "prob-fill";
        fill.style.width = `${Math.max(2, entry.probability * 100)}%`;
        track.appendChild(fill);

        const num = document.createElement("span");
        num.className = "prob-num";
        num.textContent = `${(entry.probability * 100).toFixed(1)}%`;

        row.append(tok, track, num);
        probsContainer.appendChild(row);
      });
    }
  } catch (err) {
    showError("ngram-error", err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Text";
  }
}

function renderCourses(query = "") {
  const needle = query.trim().toLowerCase();
  const container = qs("course-list");
  container.textContent = "";

  let matchedNotebooks = 0;
  allCourses.forEach((course) => {
    const filtered = course.notebooks.filter((nb) => {
      if (!needle) return true;
      return (
        nb.title.toLowerCase().includes(needle) ||
        nb.filename.toLowerCase().includes(needle) ||
        course.title.toLowerCase().includes(needle)
      );
    });
    if (!filtered.length) return;
    matchedNotebooks += filtered.length;

    const card = document.createElement("article");
    card.className = "course-card";

    const kicker = document.createElement("div");
    kicker.className = "course-kicker";
    kicker.textContent = `Course ${course.number}`;

    const heading = document.createElement("h2");
    heading.textContent = course.title;

    const list = document.createElement("ul");
    list.className = "nb-list";

    filtered.forEach((nb) => {
      const li = document.createElement("li");
      li.className = "nb-item";

      const title = document.createElement("span");
      title.textContent = nb.title;

      const links = document.createElement("span");
      links.className = "nb-links";

      const gh = document.createElement("a");
      gh.href = nb.github_url;
      gh.target = "_blank";
      gh.rel = "noopener noreferrer";
      gh.textContent = "GitHub";

      const colab = document.createElement("a");
      colab.href = nb.colab_url;
      colab.target = "_blank";
      colab.rel = "noopener noreferrer";
      colab.textContent = "Colab";

      links.append(gh, colab);
      li.append(title, links);
      list.appendChild(li);
    });

    card.append(kicker, heading, list);
    container.appendChild(card);
  });

  qs("curriculum-summary").textContent =
    `${allCourses.length} courses · ${matchedNotebooks} Jupyter notebooks`;
}

async function loadCourses() {
  try {
    const res = await fetch("/api/courses");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    allCourses = data.courses || [];
    renderCourses();
  } catch (err) {
    qs("curriculum-summary").textContent =
      `Could not load curriculum: ${err.message}`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  applyBpeSample("english");
  applyNgramSample();

  qs("bpe-preset-en").addEventListener("click", () => {
    applyBpeSample("english");
    runBpe();
  });
  qs("bpe-preset-ar").addEventListener("click", () => {
    applyBpeSample("arabic");
    runBpe();
  });
  qs("bpe-language").addEventListener("change", (e) => {
    applyBpeSample(e.target.value);
  });
  qs("bpe-form").addEventListener("submit", runBpe);

  qs("ngram-preset").addEventListener("click", () => {
    applyNgramSample();
    runNgram();
  });
  qs("ngram-form").addEventListener("submit", runNgram);

  qs("curriculum-search").addEventListener("input", (e) => {
    renderCourses(e.target.value);
  });

  checkHealth();
  runBpe();
  runNgram();
  loadCourses();
});
