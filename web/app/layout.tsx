import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RiskDrive Hazard Lab",
  description:
    "Interactive autonomous-driving replays for traffic flow, rockfall avoidance, and forward rear-end crashes.",
  icons: {
    icon: "/favicon.svg",
    shortcut: "/favicon.svg",
  },
  openGraph: {
    title: "RiskDrive Hazard Lab",
    description:
      "See how an autonomous vehicle anticipates hazards inside live highway traffic.",
    images: ["/og.png"],
  },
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
