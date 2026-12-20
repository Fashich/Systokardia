// Apply the saved theme before the page paints, so switching themes never shifts the layout.
// Loaded as a file because the Content-Security-Policy forbids inline scripts.
try {
  if (localStorage.getItem("systokardia-theme") === "light") {
    document.documentElement.dataset.theme = "light";
  }
} catch {
  // Storage blocked: keep the dark default.
}
