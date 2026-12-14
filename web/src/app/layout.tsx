import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "FeatherIQ — Badminton Skill & Rally Analytics",
  description:
    "AI-powered badminton match analysis, shuttle speed tracking, shot quality grading, and personalized coaching.",
  manifest: "/manifest.json",
};

export const viewport: Viewport = {
  themeColor: "#0ea5e9",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased selection:bg-sky-500/30">
        {children}
      </body>
    </html>
  );
}
