import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  env: { JOURNAL_PUBLIC_DEMO: process.env.JOURNAL_PUBLIC_DEMO || "0" },
  serverExternalPackages: ["@napi-rs/canvas", "pdf-parse", "pdfjs-dist"],
  outputFileTracingIncludes: {
    "/api/import/cf-statement": [
      "./node_modules/@napi-rs/canvas/**/*",
      "./node_modules/pdf-parse/**/*",
      "./node_modules/pdfjs-dist/**/*"
    ]
  }
};

export default nextConfig;
