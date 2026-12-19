// Svelte pieces of the dashboard, mounted into placeholders of python/dashboard.html (the rest of the page is still plain script there and moves here tab by tab).
import { mount } from "svelte";
import HistoryCard from "./HistoryCard.svelte";

const slot = document.getElementById("svelteHistory");
if (slot) mount(HistoryCard, { target: slot });
