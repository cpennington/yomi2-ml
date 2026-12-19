// The dashboard's front end. `npm run dev` (port 5174) serves python/dashboard.html with hot reload and proxies /api to the Python server on 8765;
// `npm run build` writes dist/app.js (+ app.css), which python/dashboard.py serves at /web/app.js when it exists.
import { defineConfig } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const PAGE = path.resolve(here, "../python/dashboard.html");

// Serve the Python dashboard's page through Vite so the HMR client is in it; a change to the page reloads the browser (its view state is kept in localStorage),
// and /web/app.js is the Svelte entry, which Vite compiles on the fly (Svelte components update in place).
function legacyPage() {
  return {
    name: "legacy-page",
    configureServer(server) {
      server.watcher.add(PAGE);
      server.watcher.on("change", (f) => { if (path.resolve(f) === PAGE) server.ws.send({ type: "full-reload" }); });
      server.middlewares.use(async (req, res, next) => {
        const url = (req.url || "").split("?")[0];
        if (url === "/" || url === "/index.html") {
          const html = await server.transformIndexHtml("/", fs.readFileSync(PAGE, "utf8"));
          res.setHeader("Content-Type", "text/html; charset=utf-8");
          res.end(html);
        } else if (url === "/web/app.js") {
          req.url = "/src/main.js";
          next();
        } else next();
      });
    },
  };
}

export default defineConfig({
  plugins: [svelte(), legacyPage()],
  server: { port: 5174, strictPort: true, host: true, proxy: { "/api": "http://localhost:8765" }, fs: { allow: [".."] } },
  build: {
    outDir: "dist",
    cssCodeSplit: false,
    rollupOptions: { input: "src/main.js", output: { entryFileNames: "app.js", chunkFileNames: "[name].js", assetFileNames: "app[extname]" } },
  },
});
