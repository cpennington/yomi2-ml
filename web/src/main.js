// Svelte pieces of the dashboard, mounted into placeholders of python/dashboard.html (the rest of the page is still plain script there and moves here tab by tab).
import { mount } from "svelte";
import HistoryCard from "./HistoryCard.svelte";
import AboutIslands from "./AboutIslands.svelte";
import SharedExploiters from "./SharedExploiters.svelte";
import MatchupRanges from "./MatchupRanges.svelte";

const slot = document.getElementById("svelteHistory");
if (slot) mount(HistoryCard, { target: slot });

const about = document.getElementById("svelteAbout");
if (about) mount(AboutIslands, { target: about });
const xexp = document.getElementById("svelteXexp");
if (xexp) mount(SharedExploiters, { target: xexp });
const ranges = document.getElementById("svelteRanges");
if (ranges) mount(MatchupRanges, { target: ranges });
