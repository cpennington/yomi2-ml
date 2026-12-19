<script>
  // "About the islands": what each island is and how it differs (/api/aboutislands, from the registry, the database and python/island_docs.py).
  import { onMount } from "svelte";
  let data = $state(null);
  let error = $state("");

  async function load() {
    try {
      const d = await (await fetch("/api/aboutislands", { cache: "no-cache" })).json();
      if (d.error) error = d.error;
      else { data = d; error = ""; }
    } catch (e) { error = String(e); }
  }
  onMount(() => { load(); const t = setInterval(load, 30000); return () => clearInterval(t); });

  const when = (r) => (r.last_activity ? new Date(r.last_activity * 1000).toLocaleDateString() : "");
  const facts = (r) => {
    const rd = r.reader || {};
    return [
      ["Start", r.start],
      ["Rounds", r.rounds ? `${r.rounds} done, last ${r.last_round}${when(r) ? " (" + when(r) + ")" : ""}` : "none yet"],
      ["Pool", r.pool],
      ["Anchored to steady", r.anchored ? "yes" : "no"],
      ["Critic", rd.critic || "not recorded"],
      ["Adapters", rd.adapters || "not recorded"],
      ["Dormant units", rd.dormant || "not recorded"],
      ["ReDo", rd.redo || "not recorded"],
      ["Character opponents", r.char_opps ? "on, beta " + r.char_opps : "off"],
    ];
  };
</script>

<div class="card" id="idCard">
  <h3 style="margin:0 0 4px">About the islands</h3>
  <div class="sub">What each island is and how they differ. The facts (status, rounds, start net, pool, trainer options, character opponents) are read from the registry, the island list and the database; the story is the short text in python/island_docs.py, with the details in docs/research-log.md.</div>
  {#if error}<div class="sub">{error}</div>{/if}
  {#if data}
    {#each data.islands as r (r.island)}
      <details style="margin:6px 0">
        <summary>
          <b>{r.island}</b>
          <span style="color:{/^training/.test(r.status) ? 'var(--good, #2a7)' : 'inherit'}">{r.status}</span>
          <span class="sub">{r.story.split(". ")[0].slice(0, 110)}</span>
        </summary>
        <div style="margin:6px 0 4px 18px">{r.story}</div>
        <table style="margin-left:18px"><tbody>
          {#each facts(r) as f (f[0])}<tr><td class="sub">{f[0]}</td><td>{f[1]}</td></tr>{/each}
        </tbody></table>
      </details>
    {/each}
    <div class="sub" style="margin-top:8px">{data.shared.exploiters}</div>
    <div class="sub">{data.shared.panel}</div>
  {/if}
</div>
