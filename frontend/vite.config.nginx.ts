import { defineConfig } from "vite";
import path from "path";

/** Bundles `nginx/pages.ts` into the one file nginx loads. */
export default defineConfig({
  build: {
    ssr: path.resolve(__dirname, "nginx/pages.ts"),
    outDir: "dist/nginx",
    target: "es2020",
    rollupOptions: { output: { entryFileNames: "pages.js" } },
    minify: false,
  },
  publicDir: false,
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./client"),
      "@shared": path.resolve(__dirname, "./shared"),
    },
  },
  ssr: { noExternal: true },
});
