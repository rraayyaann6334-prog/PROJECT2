import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  outputFileTracingIncludes: {
    "/*": ["./prisma/template.db"],
  },
  outputFileTracingExcludes: {
    "/*": [
      "./data/datasets/**/*",
      "./data/automl/**/*",
      "./data/backups/**/*",
      "./data/*.db*",
      "./.venv/**/*",
    ],
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
