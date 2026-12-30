<script>
  // Matchup estimates with the ranges that exploiters open (/api/matchupranges, python/matchup_ranges.py).
  import { onMount } from "svelte";
  let d = $state(null);
  let error = $state("");
  let show = $state("est");
  let at = $state(null);   // the cell under the pointer or the keyboard: [row, column]

  async function load() {
    try {
      const x = await (await fetch("/api/matchupranges", { cache: "no-cache" })).json();
      if (x.error) error = x.error;
      else { d = x; error = ""; }
    } catch (e) { error = String(e); }
  }
  onMount(() => { load(); const t = setInterval(load, 60000); return () => clearInterval(t); });

  const VIEWS = { est: "Estimate", low: "Lower limit", high: "Upper limit", width: "Width of the range" };
  const S = 23, L = 80;
  const pct = (x) => (x == null ? "none yet" : Math.round(100 * x) + "%");
  const cell = (a, b) => d.cells[a + "|" + b];
  const value = (c, v) => (!c ? null : v === "width" ? (c[1] == null || c[2] == null ? null : c[2] - c[1]) : c[{ est: 0, low: 1, high: 2 }[v]]);
  const holds = (c) => c && ((c[1] != null && c[1] > 0.5) || (c[2] != null && c[2] < 0.5));
  // a win rate: two colors around half; a width: one color, stronger when wider
  const fill = (x, v) => {
    if (x == null) return "var(--grid)";
    const [t, end, from] = v === "width" ? [Math.min(1, x / 0.8), "--div-pos", "--grid"] : [Math.min(1, Math.abs(x - 0.5) / 0.4), x >= 0.5 ? "--div-pos" : "--div-neg", "--div-mid"];
    return `color-mix(in srgb, var(${end}) ${Math.round(70 * t)}%, var(${from}))`;
  };
  const say = (a, b) => { const c = cell(a, b); return c ? `${a} against ${b}: estimate ${pct(c[0])}, lower limit ${pct(c[1])}, upper limit ${pct(c[2])}, ${c[3].toLocaleString()} games` + (holds(c) ? "; the favorite holds" : "") : ""; };
</script>

<div class="card" id="rangesCard">
  <h2>Matchups with exploiter ranges</h2>
  <div class="sub">The row character's win rate against the column character. The estimate is the loops' mains against themselves over their last {d ? d.rounds : 5} main rounds. The limits come from exploiters that attack one character of a main (runs of 1,000 iterations or more): what the row still wins when it is attacked, and what an exploiter wins with the row. A stronger exploiter would widen a range, so these are limits against the exploiters we have, not proven ones. New after every round.</div>
  {#if error}<div class="sub">{error}</div>{/if}
  {#if d}
    <div style="margin:8px 0">
      <b>{d.summary.both}</b> of {d.summary.matchups} matchups have limits on both sides, {d.summary.one} on one. The ranges are <b>{d.summary.width == null ? "-" : Math.round(100 * d.summary.width)}</b> points wide on average.
      {#if d.summary.holds.length}Favorites that hold over their whole range: {d.summary.holds.map(([a, b]) => `${a} over ${b}`).join(", ")}.{:else}No favorite holds over its whole range yet.{/if}
    </div>
    <div class="controls"><span class="seg">{#each Object.entries(VIEWS) as [k, name] (k)}<button class={show === k ? "on" : ""} onclick={() => (show = k)}>{name}</button>{/each}</span></div>
    <div class="sub" style="min-height:1.4em" aria-live="polite">{at ? say(...at) : "Point at a cell for its range. Blue: the row wins more; red: it loses more; an outlined cell: the favorite holds; gray: no exploiter yet."}</div>
    <div style="overflow-x:auto">
      <svg viewBox="0 0 {L + S * d.names.length + 40} {L + S * d.names.length}" style="min-width:560px;max-width:820px;width:100%;height:auto" role="img" aria-label="Matchup table, {VIEWS[show]}" onpointerleave={() => (at = null)}>
        {#each d.names as a, r (a)}
          <text x={L - 4} y={L + r * S + S * 0.68} text-anchor="end" style="font-size:10px;fill:var(--text-secondary)">{a}</text>
          <text transform="translate({L + r * S + S * 0.65},{L - 4}) rotate(-60)" style="font-size:10px;fill:var(--text-secondary)">{a}</text>
          {#each d.names as b, k (b)}
            {#if a !== b}
              {@const x = value(cell(a, b), show)}
              <g role="presentation" onpointerenter={() => (at = [a, b])}>
                <rect x={L + k * S + 1} y={L + r * S + 1} width={S - 2} height={S - 2} rx="2" fill={fill(x, show)} stroke={holds(cell(a, b)) ? "var(--text-primary)" : "none"} stroke-width="1.5" />
                {#if x != null}<text x={L + k * S + S / 2} y={L + r * S + S * 0.65} text-anchor="middle" style="font-size:9px;fill:var(--text-primary);pointer-events:none">{Math.round(100 * x)}</text>{/if}
              </g>
            {/if}
          {/each}
        {/each}
      </svg>
    </div>
    <details style="margin-top:8px">
      <summary>What each attacked character keeps ({d.attacks.length} attacks)</summary>
      <div class="sub">The main's average win rate with the character over all opponents: against itself now, and against the exploiter that attacked it. It should rise when a loop attacks the same character again.</div>
      <div class="runs" style="max-height:420px"><table><thead><tr><th>Character</th><th>Loop</th><th>Round</th><th class="num">Against itself</th><th class="num">When attacked</th></tr></thead><tbody>
        {#each d.attacks as x (x.char + x.loop)}<tr><td>{x.char}</td><td>{x.loop}</td><td>{x.round}</td><td class="num">{pct(x.own)}</td><td class="num">{pct(x.kept)}</td></tr>{/each}
      </tbody></table></div>
    </details>
  {/if}
</div>
