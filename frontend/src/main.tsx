import "@fontsource/inter/400.css";
import "@fontsource/inter/500.css";
import "@fontsource/inter/600.css";
import "@fontsource/inter/700.css";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/500.css";
import "@fontsource/stix-two-math/400.css";
import "@fontsource-variable/newsreader/opsz.css";
import "@fontsource-variable/newsreader/opsz-italic.css";
import "@fontsource-variable/noto-serif-sc";
import "katex/dist/katex.min.css";
// Tokens also register the optically scaled Latin subset for bilingual prose.
import "./styles/tokens.css";
import "./styles/primitives.css";
import "./styles/shell.css";
import "./styles/paper-canvas.css";
import "./styles/modals.css";
import "./styles/insight.css";
import "./styles/discover.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { LazyMotion, MotionConfig, domAnimation, domLayout } from "motion/react";
import { App } from "./App";

// Shared layout IDs need projection in addition to the base animation bundle.
const shellMotionFeatures = { ...domAnimation, layout: domLayout.layout };

const rootEl = document.getElementById("root");
if (!rootEl) {
  throw new Error("Root element #root not found");
}

createRoot(rootEl).render(
  <StrictMode>
    <MotionConfig reducedMotion="user">
      <LazyMotion features={shellMotionFeatures} strict>
        <App />
      </LazyMotion>
    </MotionConfig>
  </StrictMode>,
);
