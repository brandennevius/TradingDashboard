import type { Metadata } from "next";
import "./globals.css";
import "./workspace.css";
import "./reviewer-demo.css";

export const metadata: Metadata = {
  title: process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1" ? "Branden Journal | Interactive Demo" : "Monthly Trading Report",
  description: "Trading journal, portfolio exposure, and position risk."
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className={process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1" ? "reviewer-demo" : undefined}>{children}</body>
    </html>
  );
}
