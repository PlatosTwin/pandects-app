// The security headers that both nginx.conf (production) and the Vite dev
// server send. nginx.conf also sends Content-Security-Policy and
// Strict-Transport-Security, which dev leaves off. security-headers.spec.ts
// fails when these values and nginx.conf differ.
export const FRONTEND_SECURITY_HEADERS = {
  "Cross-Origin-Opener-Policy": "same-origin-allow-popups",
  "Cross-Origin-Resource-Policy": "same-origin",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=(), bluetooth=()",
  "Referrer-Policy": "strict-origin-when-cross-origin",
  "X-Content-Type-Options": "nosniff",
  // Matches CSP frame-ancestors 'none' (which wins in modern browsers);
  // DENY keeps the legacy header consistent instead of contradicting it.
  "X-Frame-Options": "DENY",
} as const;
