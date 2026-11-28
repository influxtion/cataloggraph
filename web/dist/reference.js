const byId = (id) => document.getElementById(id);
function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function showResults(response, isLive) {
  const area = byId("search-results");
  const provenance = isLive ? "Local API response" : "Recorded response";
  const top = node("div", undefined, "reference-meta");
  top.append(
    node("strong", provenance),
    node(
      "span",
      response.catalog_size.toLocaleString("en-US") +
        " reference listings · " +
        response.method,
    ),
  );
  const list = node("ol", undefined, "hits");
  for (const result of response.results) {
    const item = node("li");
    const listing = node("div");
    listing.append(
      node("strong", result.title || "Untitled offer"),
      node("span", [result.brand, result.source].filter(Boolean).join(" · ")),
    );
    item.append(
      node("span", String(result.rank), "rank"),
      listing,
      node("span", result.cosine_similarity.toFixed(3), "similarity"),
    );
    list.append(item);
  }
  const timing = response.timing_ms;
  const foot = node("p", undefined, "search-foot");
  foot.append(
    node("strong", "Cosine similarity"),
    document.createTextNode(" is displayed for each result. "),
    document.createTextNode(
      `Encoder ${timing.encode.toFixed(1)} ms · Faiss ${timing.faiss_search.toFixed(2)} ms · Service total ${timing.service_total.toFixed(1)} ms.`,
    ),
  );
  if (response.cold_index)
    foot.append(
      document.createTextNode(
        " This first request includes index and encoder initialization.",
      ),
    );
  area.replaceChildren(top, list, foot);
}

export function mountReferenceSearch(examples) {
  const mode = byId("search-mode"),
    choices = byId("saved-query"),
    current = byId("search-results"),
    saved = byId("recorded-search"),
    live = byId("live-search"),
    field = byId("query");
  examples.forEach((example, i) => choices.add(new Option(example.query, i)));
  const initial = examples.findIndex(
    (example) => example.query === "Canon EOS Rebel camera",
  );
  if (initial >= 0) choices.selectedIndex = initial;
  let controller;
  const refresh = () => {
    controller?.abort();
    const isLive = mode.value === "live";
    saved.hidden = isLive;
    live.hidden = !isLive;
    if (isLive) {
      if (!field.value)
        field.value = examples[Number(choices.value)]?.query || "";
      current.replaceChildren(
        node("p", "Submit a query to your running local API.", "search-foot"),
      );
      return;
    }
    const selected = examples[Number(choices.value)];
    if (selected) showResults(selected, false);
    else
      current.replaceChildren(
        node("p", "No recorded queries are available.", "search-foot"),
      );
  };
  mode.addEventListener("change", refresh);
  choices.addEventListener("change", refresh);
  live.addEventListener("submit", async (event) => {
    event.preventDefault();
    const query = field.value.trim();
    if (!query) return;
    controller?.abort();
    const localController = new AbortController();
    controller = localController;
    const timer = setTimeout(() => localController.abort(), 120000);
    const button = live.querySelector("button");
    button.disabled = true;
    current.replaceChildren(
      node("p", "Searching the local reference index…", "search-foot"),
    );
    try {
      const inLocalExplorer =
        ["localhost", "127.0.0.1"].includes(location.hostname) &&
        location.pathname.startsWith("/explorer/");
      const endpoint = new URL(
        "/search",
        inLocalExplorer ? location.origin : "http://127.0.0.1:8000",
      );
      endpoint.searchParams.set("q", query);
      endpoint.searchParams.set("k", "5");
      const reply = await fetch(endpoint, { signal: localController.signal });
      if (!reply.ok)
        throw new Error(
          reply.status === 503
            ? "The reference index or encoder is unavailable."
            : "The local API could not process this query.",
        );
      const result = await reply.json();
      if (mode.value === "live" && controller === localController)
        showResults(result, true);
    } catch (error) {
      if (mode.value === "live" && controller === localController) {
        const text =
          error instanceof TypeError
            ? "Could not reach the local API. Open the local explorer at http://127.0.0.1:8000/explorer/ with the service running."
            : error.name === "AbortError"
              ? "The local search timed out."
              : error.message;
        current.replaceChildren(node("p", text, "search-foot"));
      }
    } finally {
      clearTimeout(timer);
      button.disabled = false;
    }
  });
  refresh();
}
