import "@fontsource/ibm-plex-sans/latin-400.css";
import "@fontsource/ibm-plex-sans/latin-600.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "./styles.css";

import { render } from "preact";

import { App } from "./app";
import { httpFetcher } from "./lib/verify";

const root = document.getElementById("app");
if (root !== null) render(<App fetcher={httpFetcher("bundle/")} />, root);
