import type { NextConfig } from "next";
import { checkEnv } from "./scripts/check-env.mjs";

checkEnv(process.env);

const config: NextConfig = {
  output: "export",
  // Writes rate/index.html, which any static host serves at /rate/.
  trailingSlash: true,
  // This folder is the whole app; the repository root holds the Streamlit one.
  turbopack: { root: import.meta.dirname },
};

export default config;
