import type { Metadata } from "next";
import RiskDriveLab from "./RiskDriveLab";

export const metadata: Metadata = {
  title: "RiskDrive Hazard Lab",
  description:
    "Interactive replay of RiskDrive traffic, rockfall, and rear-end crash scenarios.",
};

export default function Home() {
  return <RiskDriveLab />;
}
