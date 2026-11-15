import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Wiki — LLM Wiki",
  description: "Browse LLM wiki articles and ask questions with source citations.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
