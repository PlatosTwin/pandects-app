/// <reference types="vitest/config" />
import { defineConfig, loadEnv, Plugin } from "vite";
import react from "@vitejs/plugin-react-swc";
import fs from "fs";
import path from "path";
import { releaseDefines } from "./scripts/published-release.ts";
import { FRONTEND_SECURITY_HEADERS } from "./shared/security-headers";

// https://vitejs.dev/config/
export default defineConfig(({ command, mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const host = env.VITE_DEV_HOST?.trim() || "localhost";
  const httpsCert = env.VITE_DEV_HTTPS_CERT?.trim() || "";
  const httpsKey = env.VITE_DEV_HTTPS_KEY?.trim() || "";
  const https =
    httpsCert && httpsKey
      ? { cert: httpsCert, key: httpsKey }
      : undefined;

  return {
    define: releaseDefines,
    test: { setupFiles: ["scripts/vitest-setup.ts"] },
    server: {
      host,
      port: 8080,
      https,
      middlewareMode: false,
      proxy: {
        "/api": {
          target: "http://localhost:5113",
          changeOrigin: true,
          secure: false,
        },
      },
    },
    build: {
      outDir: "dist/spa",
      manifest: true,
      sourcemap: false,
      minify: "esbuild",
      // Target modern browsers to reduce legacy JavaScript
      // This eliminates the need for polyfills and reduces bundle size
      target: "esnext",
      // CSS is automatically minified when minify is set
      rollupOptions: {
        // Cache the font and logo independently of application stylesheet changes.
        input: { index: "index.html", brand: "client/brand.css" },
        output: {
          // Optimize chunk file names for better caching
          chunkFileNames: "assets/js/[name]-[hash].js",
          entryFileNames: "assets/js/[name]-[hash].js",
          assetFileNames: (assetInfo) => {
            const sourceName =
              assetInfo.names?.[0] ?? assetInfo.originalFileNames?.[0] ?? "";
            return sourceName.endsWith(".css")
              ? "assets/css/[name]-[hash][extname]"
              : "assets/[name]-[hash][extname]";
          },
        },
      },
      // Raise Vite's chunk size warning limit (default 500 kB).
      chunkSizeWarningLimit: 1000,
    },
    plugins: [react(), devSecurityHeadersPlugin(), criticalCssPlugin()],
    resolve: {
      alias: {
        // The package names only its development build, with warnings for developers.
        ...(command === "build" && {
          "react-router/dom": path.resolve(__dirname, "node_modules/react-router/dist/production/dom-export.mjs"),
          "react-router": path.resolve(__dirname, "node_modules/react-router/dist/production/index.mjs"),
        }),
        "@": path.resolve(__dirname, "./client"),
        "@shared": path.resolve(__dirname, "./shared"),
        "@branding": path.resolve(__dirname, "../branding"),
      },
    },
  };
});

// Production headers come from nginx.conf. The dev server sends the same set
// minus CSP (Vite's dev client uses inline scripts) and HSTS (dev runs on
// localhost).
function devSecurityHeadersPlugin(): Plugin {
  const devHeaders = Object.entries(FRONTEND_SECURITY_HEADERS);
  return {
    name: "dev-security-headers",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use((_req, res, next) => {
        for (const [name, value] of devHeaders) {
          res.setHeader(name, value);
        }
        next();
      });
    },
  };
}

function criticalCssPlugin(): Plugin {
  // Both the app and the docs use the same surfaces. Ship these tokens
  // with the first paint, without duplicating them in the main stylesheet.
  const surfaces = fs.readFileSync(path.resolve(__dirname, "../branding/surfaces.css"), "utf8");
  const critical = fs.readFileSync(path.resolve(__dirname, "client/critical.css"), "utf8");

  return {
    name: "critical-css",
    transformIndexHtml(html, { server }) {
      const css = server ? surfaces : critical + surfaces;
      const nextHtml = html.replace("</head>", `<style>${css}</style></head>`);
      if (server) return nextHtml;

      return nextHtml.replace(
        /<script\s+type="module"/g,
        '<script type="module" data-cfasync="false"',
      );
    },
  };
}
