import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vitest/config";

// Static build only (ADR 0008, ADR 0009): no server, no third-party requests at runtime.
export default defineConfig({
  base: "./",
  plugins: [tailwindcss()],
  oxc: {
    jsx: { runtime: "automatic", importSource: "preact" },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    assetsInlineLimit: 0,
    sourcemap: false,
  },
  test: {
    include: ["test/**/*.test.ts", "test/**/*.test.tsx"],
  },
});
