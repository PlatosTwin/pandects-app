import { defineConfig, loadEnv, Plugin } from "vite";
import react from "@vitejs/plugin-react-swc";
import fs from "fs";
import path from "path";
import { FRONTEND_SECURITY_HEADERS } from "./shared/security-headers";

// https://vitejs.dev/config/
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const host = env.VITE_DEV_HOST?.trim() || "localhost";
  const httpsCert = env.VITE_DEV_HTTPS_CERT?.trim() || "";
  const httpsKey = env.VITE_DEV_HTTPS_KEY?.trim() || "";
  const https =
    httpsCert && httpsKey
      ? { cert: httpsCert, key: httpsKey }
      : undefined;

  return {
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
      sourcemap: false,
      minify: "esbuild",
      // Target modern browsers to reduce legacy JavaScript
      // This eliminates the need for polyfills and reduces bundle size
      target: "esnext",
      // CSS is automatically minified when minify is set
      rollupOptions: {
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
  const devHeaders = Object.entries(FRONTEND_SECURITY_HEADERS).filter(
    ([name]) => name !== "Content-Security-Policy" && name !== "Strict-Transport-Security",
  );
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
  const criticalPath = path.resolve(__dirname, "client/critical.css");
  const criticalCss = fs.existsSync(criticalPath)
    ? fs.readFileSync(criticalPath, "utf8").trim()
    : "";

  return {
    name: "critical-css",
    apply: "build",
    transformIndexHtml(html, ctx) {
      let nextHtml = html;

      if (criticalCss) {
        nextHtml = nextHtml.replace(
          "</head>",
          `<style>${criticalCss}</style></head>`,
        );
      }

      // Add DNS prefetch for analytics, which is loaded after initial paint.
      const dnsPrefetch = `
  <link rel="dns-prefetch" href="https://www.googletagmanager.com" />`;

      nextHtml = nextHtml.replace("</head>", `${dnsPrefetch}</head>`);

      // Add preload hints for LCP image only if not already present (index.html may have them)
      const headLinks: string[] = nextHtml.match(/<link[^>]+>/g) ?? [];
      const hasLogoPreload = headLinks.some(
        (link) =>
          link.includes("rel=\"preload\"") &&
          link.includes("logo-128") &&
          link.includes("as=\"image\""),
      );
      if (ctx?.bundle && !hasLogoPreload) {
        const preloadHints: string[] = [];
        for (const [, chunk] of Object.entries(ctx.bundle)) {
          if (chunk.type === "asset") {
            const assetFileName = chunk.fileName;
            if (assetFileName.includes("logo-128")) {
              if (assetFileName.endsWith(".webp")) {
                preloadHints.push(
                  `  <link rel="preload" href="/${assetFileName}" as="image" type="image/webp" />`,
                );
              } else if (assetFileName.endsWith(".png")) {
                preloadHints.push(
                  `  <link rel="preload" href="/${assetFileName}" as="image" type="image/png" />`,
                );
              }
            }
          }
        }
        if (preloadHints.length > 0) {
          nextHtml = nextHtml.replace(
            "</head>",
            `\n${preloadHints.join("\n")}\n</head>`,
          );
        }
      }

      return nextHtml.replace(
        /<script\s+type="module"/g,
        '<script type="module" data-cfasync="false"',
      );
    },
  };
}
