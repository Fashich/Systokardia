export type Theme = "dark" | "light";

const KEY = "systokardia-theme";

/** The theme currently applied by theme-init.js or by the toggle. */
export function currentTheme(): Theme {
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}

/** Apply a theme and remember it on this device only (never sent anywhere). */
export function applyTheme(theme: Theme): void {
  if (theme === "light") {
    document.documentElement.dataset.theme = "light";
  } else {
    delete document.documentElement.dataset.theme;
  }
  try {
    localStorage.setItem(KEY, theme);
  } catch {
    // Storage blocked: the choice lasts for this page view only.
  }
}
