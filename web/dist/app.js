import { mountReferenceSearch } from "./reference.js";
const $ = (id) => document.getElementById(id);
const ns = "http://www.w3.org/2000/svg";
const fmt = (n) => (Number.isFinite(n) ? n.toLocaleString("en-US") : "—");
const pct = (n) => (Number.isFinite(n) ? (n * 100).toFixed(1) + "%" : "—");
const colors = ["#315dc4", "#18847b"];
function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function svg(tag, attrs, text) {
  const node = document.createElementNS(ns, tag);
  for (const [key, value] of Object.entries(attrs))
    node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}
let data,
  current = 0,
  selected;
function metric(value, label) {
  const node = element("div");
  node.append(element("strong", value), element("span", label));
  $("scope").append(node);
}
function draw(target, example, small) {
  const canvas = $(target);
  canvas.replaceChildren();
  const w = small ? 490 : 620,
    h = small ? 188 : 300;
  const points = new Map(),
    nodes = [];
  example.groups.forEach((group, groupIdx) => {
    const x = w * (example.groups.length < 2 ? 0.5 : [0.27, 0.73][groupIdx]),
      y = h * 0.48;
    const color = colors[groupIdx],
      spreadX = w * 0.145,
      spreadY = h * 0.31;
    canvas.append(
      svg("ellipse", {
        cx: x,
        cy: y,
        rx: spreadX * 1.32,
        ry: spreadY * 1.32,
        fill: color,
        "fill-opacity": 0.045,
        stroke: color,
        "stroke-opacity": 0.22,
        "stroke-dasharray": "4 5",
      }),
    );
    const coordinates = [
      [0.83, -0.45],
      [-0.77, -0.55],
      [-0.77, 0.63],
      [0.8, 0.63],
      [0.03, -0.98],
    ];
    group.forEach((row, index) => {
      const [dx, dy] = coordinates[index];
      const px = x + dx * spreadX,
        py = y + dy * spreadY;
      canvas.append(
        svg("line", {
          x1: x,
          y1: y,
          x2: px,
          y2: py,
          stroke: color,
          "stroke-width": 1.7,
          "stroke-opacity": 0.65,
        }),
      );
      points.set(row.id, [px, py]);
      nodes.push({ row, index, groupIdx, px, py, color });
    });
    canvas.append(
      svg("rect", {
        x: x - 11,
        y: y - 11,
        width: 22,
        height: 22,
        rx: 4,
        fill: color,
        transform: `rotate(45 ${x} ${y})`,
      }),
      svg(
        "text",
        {
          x,
          y: y + 4,
          "text-anchor": "middle",
          fill: "white",
          "font-family": "monospace",
          "font-size": 12,
        },
        groupIdx ? "B" : "A",
      ),
    );
  });
  if (example.edge && example.edge.every((id) => points.has(id))) {
    const [[x1, y1], [x2, y2]] = example.edge.map((id) => points.get(id));
    canvas.append(
      svg("line", {
        x1,
        y1,
        x2,
        y2,
        stroke: "#7b6343",
        "stroke-width": 2,
        "stroke-dasharray": "5 4",
      }),
    );
  }
  nodes.forEach(({ row, index, groupIdx, px, py, color }) => {
    const node = svg(
      "g",
      small
        ? {}
        : {
            class: "graph-node",
            role: "button",
            tabindex: 0,
            "aria-label": `Inspect ${row.title} from ${row.source}`,
            "aria-pressed": String(selected === row.id),
          },
    );
    if (!small && selected === row.id)
      node.append(
        svg("circle", {
          cx: px,
          cy: py,
          r: 14,
          fill: "none",
          stroke: color,
          "stroke-width": 2,
        }),
      );
    node.append(
      svg("circle", {
        cx: px,
        cy: py,
        r: small ? 6.5 : 9,
        fill: "white",
        stroke: color,
        "stroke-width": 2.5,
      }),
    );
    const label = small
      ? `${groupIdx ? "B" : "A"}${index + 1}`
      : `${groupIdx ? "B" : "A"}${index + 1} · ${row.source
          .replace(/^www\./, "")
          .split(".")[0]
          .slice(0, 9)}`;
    node.append(
      svg(
        "text",
        {
          x: px,
          y: py + (small ? 18 : 22),
          "text-anchor": "middle",
          fill: "#364e64",
          "font-size": small ? 10 : 13,
          "font-family": "Consolas,monospace",
          "paint-order": "stroke",
          stroke: "#f7fafb",
          "stroke-width": 3,
        },
        label,
      ),
    );
    if (!small) {
      const select = () => {
        selected = row.id;
        draw("graph", example, false);
        showDetail(example, row, groupIdx);
        const active = canvas.querySelector('[aria-pressed="true"]');
        active?.focus({ preventScroll: true });
      };
      node.addEventListener("click", select);
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          select();
        }
      });
    }
    canvas.append(node);
  });
}
function showDetail(example, row, groupIdx) {
  const detail = $("detail"),
    dl = element("dl");
  detail.replaceChildren(
    element("div", `LISTING / CLUSTER ${groupIdx ? "B" : "A"}`, "kicker"),
    element("h3", row.title),
    dl,
  );
  const fields = {
    Source: row.source,
    "Listing ID": row.id.split("//").at(-1),
    Brand: row.brand || "Unspecified",
  };
  const add = (list, obj) =>
    Object.entries(obj).forEach(([key, v]) => {
      const div = element("div");
      div.append(element("dt", key), element("dd", v));
      list.append(div);
    });
  if (row.model_code) fields["Dominant title token"] = row.model_code;
  add(dl, fields);
  const facts = element("dl");
  detail.append(element("div", "EXAMPLE EVIDENCE", "kicker"), facts);
  if (example.edge) {
    const labels = example.edge.map((id) => {
      for (const [g, rows] of example.groups.entries()) {
        const i = rows.findIndex((r) => r.id === id);
        if (i >= 0) return (g ? "B" : "A") + (i + 1);
      }
      return id;
    });
    detail.append(
      element(
        "p",
        "Evidence refers to the selected example pair " +
          labels.join(" and ") +
          ".",
      ),
    );
  }
  add(facts, example.details);
  const pick = $("listing");
  if (pick) pick.value = row.id;
}
function selectExample() {
  current = Number($("example").value);
  const ex = data.examples[current];
  if (!ex) {
    $("detail").textContent = "No recorded example available.";
    return;
  }
  selected = ex.groups[0][0].id;
  const select = element("select"),
    label = element("label", "Listing");
  select.id = "listing";
  label.htmlFor = "listing";
  ex.groups.forEach((group, g) =>
    group.forEach((r, i) =>
      select.append(
        new Option((g ? "B" : "A") + (i + 1) + " · " + r.source, r.id),
      ),
    ),
  );
  $("node-picker").replaceChildren(label, select);
  select.addEventListener("change", () => {
    selected = select.value;
    draw("graph", ex, false);
    for (const [g, group] of ex.groups.entries()) {
      const row = group.find((r) => r.id === selected);
      if (row) showDetail(ex, row, g);
    }
  });
  draw("graph", ex, false);
  showDetail(ex, ex.groups[0][0], 0);

  document.querySelector(".legend").replaceChildren();
  ex.groups.forEach((group, i) => {
    const span = element("span"),
      dot = element("i", undefined, i ? "teal" : "blue");
    span.append(
      dot,
      document.createTextNode(
        `Cluster ${i ? "B" : "A"} (${group.length} shown)`,
      ),
    );
    document.querySelector(".legend").append(span);
  });
  const edge = element("span");
  edge.append(element("b"), document.createTextNode("Membership"));
  document.querySelector(".legend").append(edge);
  if (ex.edge) {
    const p = element("span");
    p.append(
      element("b", undefined, "focuspair"),
      document.createTextNode("Example pair"),
    );
    document.querySelector(".legend").append(p);
  }
}
const names = {
  impact: "Impact-weighted review",
  uncertainty: "Uncertainty-only review",
  connected_components: "Connected components",
  all_candidates: "Fully scored candidates",
  lexical_components: "Model-number baseline",
  model_number: "Model-number baseline",
  model_number_key: "Model-number baseline",
  seed: "Cheap-only clustering",
};
function drawCurve(dest, runs, budget) {
  const view = element("div", undefined, "curve-panel");
  const intro = element("div");
  intro.append(
    element("h3", "False matches by budget"),
    element("p", "Cross-source pairs linked across different gold products."),
  );
  const legend = element("div", undefined, "curve-key");
  ["impact", "uncertainty"].forEach((p, i) => {
    const line = element("span", names[p]);
    line.className = i ? "color-teal" : "color-blue";
    legend.append(line);
  });
  intro.append(legend);
  view.append(intro);
  const plot = svg("svg", {
    viewBox: "0 0 500 174",
    role: "img",
    "aria-label":
      "False matches at recorded verifier budgets. Values appear in the table for the selected budget.",
  });
  const subset = runs.filter((r) =>
    ["impact", "uncertainty"].includes(r.policy),
  );
  const maxX = Math.max(1, ...subset.map((r) => r.budget)),
    maxY = Math.max(
      4,
      Math.ceil(Math.max(...subset.map((r) => r.metrics.cross_source.fp)) / 4) *
        4,
    );
  const x = (b) => 38 + (439 * b) / maxX,
    y = (n) => 139 - (112 * n) / maxY;
  for (const v of [0, maxY / 2, maxY]) {
    plot.append(
      svg("line", { x1: 38, y1: y(v), x2: 478, y2: y(v), stroke: "#d4dfe5" }),
      svg("text", { x: 30, y: y(v) + 4, "text-anchor": "end" }, String(v)),
    );
  }
  const budgets = [...new Set(subset.map((r) => r.budget))].sort(
    (a, b) => a - b,
  );
  budgets.forEach((b) =>
    plot.append(
      svg("text", { x: x(b), y: 161, "text-anchor": "middle" }, String(b)),
    ),
  );
  plot.append(
    svg("line", {
      x1: x(budget),
      x2: x(budget),
      y1: 15,
      y2: 139,
      stroke: "#879bad",
      "stroke-dasharray": "3 3",
    }),
  );
  ["impact", "uncertainty"].forEach((policy, i) => {
    const ordered = subset
      .filter((r) => r.policy === policy)
      .sort((a, b) => a.budget - b.budget);
    plot.append(
      svg("polyline", {
        points: ordered
          .map((r) => x(r.budget) + "," + y(r.metrics.cross_source.fp))
          .join(" "),
        fill: "none",
        stroke: colors[i],
        "stroke-width": 2.5,
        "stroke-dasharray": i ? "5 3" : "none",
      }),
    );
    ordered.forEach((r) => {
      const circle = svg("circle", {
        cx: x(r.budget),
        cy: y(r.metrics.cross_source.fp),
        r: r.budget === budget ? 6 : 3,
        fill: i ? "white" : colors[i],
        stroke: colors[i],
        "stroke-width": 2,
      });
      circle.append(
        svg(
          "title",
          {},
          names[policy] +
            ": " +
            r.metrics.cross_source.fp +
            " false matches at " +
            r.budget +
            " calls",
        ),
      );
      plot.append(circle);
    });
  });
  view.append(plot);
  dest.append(view);
}
function headlineResults() {
  const block = data.wdc?.block,
    unseen = data.wdc?.unseen,
    cards = [];
  const audit = block?.overlap_audit,
    pct2 = (n) => (n * 100).toFixed(2) + "%";
  const metrics = audit?.retrieval || block?.retrieval;
  const hybrid = metrics?.hybrid?.["20"],
    lexical = metrics?.bm25?.["20"];
  if (hybrid && lexical) {
    const scope = audit
      ? `Post hoc audit of ${fmt(audit.remaining_pairs)} pairs absent from development.`
      : "Official test split with repeated development pairs.";
    cards.push({
      title: "WDC Block · Retrieval",
      value: pct2(hybrid.recall) + " recall@20",
      context: `${scope} Rank fusion found ${fmt(hybrid.hits)}/${fmt(hybrid.positives)} matches in ${fmt(block.references)} offers. BM25 found ${fmt(lexical.hits)} (${pct2(lexical.recall)}), a difference of ${fmt(hybrid.hits - lexical.hits)} matches.`,
    });
  }
  if (unseen?.pair?.blend) {
    const outcome = unseen.pair.blend,
      comparison = unseen.pair[unseen.selected_fast],
      audit = unseen.split_audit;
    const model = unseen.backbone?.toLowerCase().includes("roberta")
      ? "RoBERTa"
      : "The selected matcher";
    cards.push({
      title: "WDC Products unseen · Matching",
      value: pct2(outcome.f1) + " F1",
      context: `${model} scored ${fmt(outcome.n)} test pairs across ${fmt(audit.test_entities)} products. ${fmt(audit.train_test_common_entities)} test products appeared in training. Boosted trees reached ${pct2(comparison.f1)} F1.`,
    });
  }
  if (audit?.pair_methods?.blend) {
    const selected = audit.pair_methods.blend,
      cheap = audit.pair_methods[block.selected_fast];
    cards.push({
      title: "WDC Block · Matching",
      value: pct2(selected.f1) + " F1",
      context: `On ${fmt(audit.remaining_pairs)} pairs absent from development, the selected matcher scored ${pct2(selected.f1)} F1 and boosted trees scored ${pct2(cheap.f1)}. Products can recur across splits.`,
    });
  }
  if (!cards.length) return false;
  const rows = data.graph?.runs || [],
    cheap = rows.find((r) => r.policy === "lexical_components"),
    impact = rows.find(
      (r) => r.policy === "impact" && r.budget === data.graph.primary?.budget,
    );
  if (cheap && impact)
    cards.push({
      title: "ALASKA · Clustering",
      value: pct(cheap.metrics.cross_source.f1) + " F1",
      context: `With zero verifier calls, the model-number baseline made ${fmt(cheap.metrics.cross_source.fp)} false cross-store links. Impact review made ${fmt(impact.metrics.cross_source.fp)} at ${fmt(impact.calls)} calls.`,
    });
  const strip = $("scope");
  strip.replaceChildren();
  strip.classList.add("outcomes");
  strip.parentElement.setAttribute("aria-label", "Held-out benchmark results");
  for (const card of cards) {
    const article = element("div");
    article.append(
      element("small", card.title),
      element("strong", card.value),
      element("span", card.context),
    );
    strip.append(article);
  }
  return true;
}
const retrievalNames = {
  bm25: "BM25",
  dense: "Frozen MiniLM",
  trained: "Fine-tuned MiniLM",
  hybrid: "Rank fusion",
  reranked: "Reranked candidates",
};
const pairNames = {
  logistic: "Logistic regression",
  gbdt: "Boosted trees",
  cross: "Cross-encoder",
  blend: "Selected recipe",
};
function wdcSummary() {
  const dest = $("wdc-results"),
    all = data.wdc || {};
  if (!Object.keys(all).length) return;
  dest.replaceChildren(
    element("h3", "Retrieval and pair scoring"),
    element(
      "p",
      "Official WDC held-out splits evaluate candidate retrieval and binary matching separately from the ALASKA cluster study.",
    ),
  );
  const audit = all.block?.overlap_audit;
  if (audit) {
    const note = element(
      "p",
      `The official WDC Block test below includes ${fmt(audit.excluded_pairs)} development-pair repeats (${fmt(audit.overlap_train)} training, ${fmt(audit.overlap_valid)} validation). The headline uses a post hoc audit of the remaining ${fmt(audit.remaining_pairs)} pairs, including ${fmt(audit.remaining_positives)} positives. Models, thresholds and rankings were frozen. Products may recur. `,
      "audit-note",
    );
    const link = element("a", "Download overlap audit (JSON)");
    link.href = "wdc-overlap-audit.json";
    link.download = "wdc-overlap-audit.json";
    note.append(link);
    dest.append(note);
  }
  function table(headers, values) {
    const outer = element("div", undefined, "table-scroll"),
      t = element("table"),
      h = element("thead"),
      hr = element("tr"),
      body = element("tbody");
    headers.forEach((v) => hr.append(element("th", v)));
    h.append(hr);
    values.forEach((row) => {
      const r = element("tr");
      row.forEach((v) => r.append(element("td", v)));
      body.append(r);
    });
    t.append(h, body);
    outer.append(t);
    dest.append(outer);
  }
  const retrieval = all.block?.retrieval || {};
  if (Object.keys(retrieval).length)
    table(
      [
        "WDC Block official retrieval",
        "Recall@5",
        "Recall@20",
        "Recall@50",
        "Recall@100",
      ],
      Object.entries(retrieval).map(([name, ks]) => [
        retrievalNames[name] || name,
        ...["5", "20", "50", "100"].map((k) => pct(ks[k]?.recall)),
      ]),
    );
  const labels = { block: "WDC Block official", unseen: "WDC Products unseen" },
    rows = [];
  for (const [key, d] of Object.entries(all))
    for (const [name, m] of Object.entries(d.pair || {})) {
      rows.push([
        labels[key] + " · " + (pairNames[name] || name),
        fmt(m.n),
        pct(m.precision),
        pct(m.recall),
        pct(m.f1),
      ]);
    }
  if (rows.length)
    table(
      ["Pair classifier", "Labeled pairs", "Precision", "Recall", "F1"],
      rows,
    );
}
function benchmark() {
  const dest = $("benchmark-results"),
    runs = data.graph?.runs || [],
    budget = Number($("budget").value);
  dest.replaceChildren();
  if (!runs.length) {
    dest.append(element("p", "Held-out policy results are pending.", "empty"));
    return;
  }
  drawCurve(dest, runs, budget);
  const table = element("table"),
    thead = element("thead"),
    head = element("tr"),
    tbody = element("tbody"),
    wrap = element("div", undefined, "table-scroll");
  [
    "Policy",
    "Verifier calls",
    "False matches",
    "Precision",
    "Recall",
    "F1",
  ].forEach((n) => head.append(element("th", n)));
  thead.append(head);
  table.append(thead, tbody);
  wrap.append(table);
  dest.append(wrap);
  const order = [
    "lexical_components",
    "impact",
    "uncertainty",
    "connected_components",
    "all_candidates",
  ];
  const visible = runs
    .filter((r) =>
      ["impact", "uncertainty"].includes(r.policy) ? r.budget === budget : true,
    )
    .sort((a, b) => order.indexOf(a.policy) - order.indexOf(b.policy));
  for (const run of visible) {
    const tr = element("tr"),
      m = run.metrics.cross_source;
    [
      names[run.policy] || run.policy.replaceAll("_", " "),
      fmt(run.calls),
      fmt(m.fp),
      pct(m.precision),
      pct(m.recall),
      pct(m.f1),
    ].forEach((v) => tr.append(element("td", v)));
    tbody.append(tr);
  }
  const primary = data.graph.primary,
    lexical = runs.find((r) => r.policy === "lexical_components");
  if (primary && typeof primary.met === "boolean") {
    const p = element(
      "p",
      `At the primary budget of ${primary.budget} verifier calls, impact-weighted review produced ${fmt(primary.impact_fp)} false matches versus ${fmt(primary.uncertainty_fp)} for uncertainty-only review. The experiment ${primary.met ? "met" : "missed"} its prespecified target.`,
      "benchnote",
    );
    if (lexical)
      p.append(
        document.createTextNode(
          ` The model-number baseline reached ${pct(lexical.metrics.cross_source.f1)} F1 with ${fmt(lexical.metrics.cross_source.fp)} false matches and zero verifier calls.`,
        ),
      );
    p.className = "primary-result";
    dest.prepend(p);
  }
  dest.append(
    element(
      "p",
      "Each verifier call scores one candidate pair with the cross-encoder. All policies use the same candidate graph, including its embedding cost. Quality metrics count cross-source pairs implied by the final clusters.",
      "benchnote",
    ),
  );
}
async function start() {
  const response = await fetch("demo.json");
  if (!response.ok) throw Error();
  data = await response.json();
  const cohort = data.cohort?.test,
    scale = data.scale;
  const dense = data.wdc?.block?.frozen_dense_resources;
  const count = dense?.indexed ?? scale?.indexed,
    bytes = dense?.index_bytes ?? scale?.serialized_bytes;
  metric(fmt(cohort?.records), "Held-out monitor listings");
  metric(fmt(cohort?.entities), "Known monitor identities");
  metric(fmt(count), "WDC listings indexed");
  metric(
    Number.isFinite(bytes) ? fmt(Math.round(bytes / 1024 ** 2)) + " MiB" : "—",
    "Serialized WDC index",
  );
  if (dense) {
    $("scale-method").textContent =
      `The final WDC run loaded the frozen encoder and embedded ${fmt(dense.indexed)} in-memory offers in ${dense.encode_reference_seconds.toFixed(2)} seconds. HNSW construction took another ${dense.build_seconds.toFixed(2)} seconds. Across ${fmt(dense.audit_queries)} single-query top-${fmt(dense.k)} lookups on precomputed vectors, p95 was ${dense.single_search_p95_ms.toFixed(3)} ms.`;
  } else {
    $("scale-method").textContent = scale
      ? `A separate feasibility run read, encoded and indexed ${fmt(scale.indexed)} WDC offers in ${scale.seconds_to_read_encode_and_index.toFixed(2)} seconds with pretrained MiniLM and Faiss HNSW. These measurements describe resource use.`
      : "Scale measurements are pending.";
  }
  data.examples.forEach((ex, i) =>
    $("example").append(new Option(ex.label, i)),
  );
  if (data.examples.length) {
    const ex = data.examples[0];
    draw("herograph", ex, true);
    $("hero-caption").textContent =
      ex.origin +
      " · " +
      ex.groups.reduce((n, g) => n + g.length, 0) +
      " listings shown";
    selectExample();
  } else {
    $("hero-caption").textContent = "No recorded example available.";
  }
  $("example").addEventListener("change", selectExample);
  const budgets = [
    ...new Set(
      (data.graph.runs || [])
        .filter((r) => r.policy === "impact")
        .map((r) => r.budget),
    ),
  ].sort((a, b) => a - b);
  budgets.forEach((b) => $("budget").append(new Option(`${fmt(b)} calls`, b)));
  if (!budgets.length) {
    $("budget").append(new Option("Pending"));
    $("budget").disabled = true;
  }
  if (budgets.includes(256)) $("budget").value = "256";
  mountReferenceSearch(data.search?.queries || []);
  headlineResults();
  wdcSummary();
  benchmark();
  $("budget").addEventListener("change", benchmark);
}
$("match").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.currentTarget,
    output = $("match-result"),
    button = form.querySelector("button");
  const value = new FormData(form);
  button.disabled = true;
  output.textContent = "Contacting local matcher…";
  try {
    const isLocalService =
      ["localhost", "127.0.0.1"].includes(location.hostname) &&
      location.pathname.startsWith("/explorer/");
    const url = isLocalService ? "/match" : "http://127.0.0.1:8000/match";
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(20000),
      body: JSON.stringify({
        left: { id: "a", source: "manual", title: value.get("left") },
        right: { id: "b", source: "manual", title: value.get("right") },
        model: "fast",
      }),
    });
    if (!r.ok) {
      output.textContent =
        r.status === 503
          ? "The local model is unavailable."
          : "The local API rejected this request.";
      return;
    }
    const result = await r.json();
    output.textContent = "Match probability: " + pct(result.probability);
  } catch {
    output.textContent =
      "Could not reach the local API. Open the explorer at http://127.0.0.1:8000/explorer/ with the service running.";
  } finally {
    button.disabled = false;
  }
});
start().catch(() => {
  $("hero-caption").textContent = "Recorded data could not be loaded.";
  $("detail").textContent = "Reload to request the benchmark snapshot again.";
});
