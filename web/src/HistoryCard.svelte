<script>
  import { marked } from "marked";
  // Experiment history: the research log's entries and the docs/results write-ups, from the database (/api/history), newest first.
  let entries = $state([]);
  let query = $state("");
  let showAll = $state(false);
  let error = $state("");

  async function load() {
    try {
      const r = await fetch("/api/history", { cache: "no-cache" });
      entries = (await r.json()).history || [];
      error = "";
    } catch (e) {
      error = String(e);
    }
  }
  load();

  // The entries are our own repository's markdown (docs/research-log.md, docs/results), so they are rendered as written.
  marked.setOptions({ gfm: true, breaks: false });
  const md = (text) => marked.parse(text || "");

  const shown = $derived.by(() => {
    const q = query.toLowerCase().trim();
    return entries.filter(
      (h) => (showAll || /(^|\n)Result/.test(h.body) || h.jobs.length || h.tags.startsWith("results:")) && (!q || (h.title + " " + h.tags + " " + h.body).toLowerCase().includes(q)),
    );
  });
</script>

<div class="card">
  <h2>Experiment history</h2>
  <div class="sub">
    {shown.length} of {entries.length} entries from docs/research-log.md and docs/results (imported into the database by yomi sync). Each shows the text and the stored results of the queue jobs it names.
    <button onclick={load}>reload</button>
  </div>
  <div class="controls">
    <input bind:value={query} placeholder="search the research log and results (title, tags, text)" style="min-width:320px" />
    <label><input type="checkbox" bind:checked={showAll} /> show all entries (default: entries with a Result, results notes or queue jobs)</label>
  </div>
  {#if error}<div class="empty">{error}</div>{/if}
  <div style="max-height:640px;overflow:auto">
    {#each shown as h (h.day + h.title)}
      <details style="border-bottom:1px solid var(--border);padding:6px 0">
        <summary>
          <b>{h.day}</b>
          {h.title}
          {#if h.tags.startsWith("results:")}<span class="badge">write-up</span>{/if}
          {#if h.jobs.length}<span class="badge old">{h.jobs.length} job result{h.jobs.length > 1 ? "s" : ""}</span>{/if}
        </summary>
        {#if h.tags}<div class="sub">{h.tags}</div>{/if}
        <div class="md">{@html md(h.body)}</div>
        {#each h.jobs as j (j.id)}
          <div class="sub mono" style="white-space:pre-wrap"><b>{j.id}</b> ({j.state}): {j.result}</div>
        {/each}
      </details>
    {:else}
      <div class="empty">No entries match.</div>
    {/each}
  </div>
</div>

<style>
  .md { margin: 6px 0 6px 6px; line-height: 1.45; overflow-wrap: anywhere; }
  .md :global(h1), .md :global(h2), .md :global(h3), .md :global(h4) { font-size: 1em; margin: 10px 0 4px; }
  .md :global(h2) { font-size: 1.05em; }
  .md :global(p) { margin: 4px 0; }
  .md :global(ul), .md :global(ol) { margin: 4px 0; padding-left: 22px; }
  .md :global(code) { font-family: ui-monospace, Consolas, monospace; font-size: 0.92em; background: var(--surface-1, #0001); padding: 0 3px; border-radius: 3px; }
  .md :global(pre) { background: var(--surface-1, #0001); padding: 8px; border-radius: 6px; overflow-x: auto; }
  .md :global(pre code) { background: none; padding: 0; }
  .md :global(table) { width: auto; border-collapse: collapse; margin: 6px 0; }
  .md :global(th), .md :global(td) { border: 1px solid var(--border, #8884); padding: 3px 8px; text-align: left; }
  .md :global(a) { color: inherit; text-decoration: underline; }
</style>
