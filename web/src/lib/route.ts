import { useEffect, useState } from "preact/hooks";

/** Screens active in v0.1. Add a screen here only when its item is built. */
export const SCREENS = [
  { id: "overview", code: "OV", label: "Overview", hash: "#/", command: "systokardia ledger check" },
  {
    id: "verify",
    code: "LG",
    label: "Verify",
    hash: "#/verify",
    command: "systokardia verify-static site/bundle",
  },
] as const;

export type Screen = (typeof SCREENS)[number];

/** The screen named by a location hash; unknown hashes fall back to the overview. */
export function screenFor(hash: string): Screen {
  return SCREENS.find((s) => s.hash === hash && s.id !== "overview") ?? SCREENS[0];
}

/** The current screen, following hash changes. */
export function useScreen(): Screen {
  const [screen, setScreen] = useState(() => screenFor(window.location.hash));
  useEffect(() => {
    const onChange = (): void => {
      setScreen(screenFor(window.location.hash));
    };
    window.addEventListener("hashchange", onChange);
    return () => {
      window.removeEventListener("hashchange", onChange);
    };
  }, []);
  return screen;
}
