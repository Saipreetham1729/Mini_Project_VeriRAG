import type { Metadata } from "next";
import { Plus_Jakarta_Sans, JetBrains_Mono } from "next/font/google";
import { InteractiveGridBackground } from "@/components/InteractiveGridBackground";
import "./globals.css";

const plusJakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  variable: "--font-sans",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "VeriRAG — Black-Box RAG Hallucination Auditor",
  description:
    "Automated Black-Box Hallucination Detection and Groundedness Evaluation for RAG Systems",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${plusJakarta.variable} ${jetbrainsMono.variable}`}>
      <body className="font-sans antialiased text-[#334155] selection:bg-[#4F46E5]/15 selection:text-[#0B0F19]">
        <InteractiveGridBackground />
        <div className="relative z-10">{children}</div>
      </body>
    </html>
  );
}
