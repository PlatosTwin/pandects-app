import "./global.css";

import { createRoot, hydrateRoot } from "react-dom/client";
import { App } from "@/App";
import { scheduleWhenBrowserIdle } from "@/lib/idle";

const container = document.getElementById("root")!;
if (container.hasChildNodes()) {
  hydrateRoot(container, <App />);
} else {
  createRoot(container).render(<App />);
}

scheduleWhenBrowserIdle(() => {
  void import("@/lib/clear-focus").then((mod) => mod.keepFocusClearOfBars()).catch(() => {});
});
