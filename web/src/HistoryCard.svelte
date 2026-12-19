<script>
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
        <div style="white-space:pre-wrap;margin:6px 0">{h.body}</div>
        {#each h.jobs as j (j.id)}
          <div class="sub mono" style="white-space:pre-wrap"><b>{j.id}</b> ({j.state}): {j.result}</div>
        {/each}
      </details>
    {:else}
      <div class="empty">No entries match.</div>
    {/each}
  </div>
</div>
