"use client";

import { motion } from "framer-motion";
import { ShieldCheck, Database, PlayCircle, BarChart3 } from "lucide-react";

export type StepId = "knowledge" | "audit" | "scorecard";

interface NavbarProps {
  activeStep: StepId;
  onSelectStep: (step: StepId) => void;
  backendOnline: boolean | null;
}

const STEPS: { id: StepId; label: string; icon: typeof Database }[] = [
  { id: "knowledge", label: "1. Knowledge Base", icon: Database },
  { id: "audit", label: "2. Run Audit", icon: PlayCircle },
  { id: "scorecard", label: "3. Trust Scorecard", icon: BarChart3 },
];

export function Navbar({ activeStep, onSelectStep, backendOnline }: NavbarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-[#E5E7EB] bg-[#FFFFFF]/85 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-8 py-4">
        <div className="flex items-center gap-3.5">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#4F46E5] text-[#FFFFFF] shadow-[inset_0_1px_0_rgba(255,255,255,0.25),0_2px_8px_rgba(79,70,229,0.25)]">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2.5">
              <span className="text-lg font-bold tracking-tight text-[#0B0F19]">
                VeriRAG
              </span>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold border ${
                  backendOnline === true
                    ? "bg-emerald-50 text-emerald-800 border-emerald-200"
                    : backendOnline === false
                    ? "bg-rose-50 text-rose-800 border-rose-200"
                    : "bg-[#F6F5F1] text-[#334155] border-[#E5E7EB]"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    backendOnline === true
                      ? "bg-emerald-600"
                      : backendOnline === false
                      ? "bg-rose-600"
                      : "bg-[#64748B]"
                  }`}
                />
                {backendOnline === true
                  ? "API Connected"
                  : backendOnline === false
                  ? "API Offline"
                  : "Checking API..."}
              </span>
            </div>
            <p className="text-xs font-medium text-[#334155]">
              Black-Box RAG Hallucination &amp; Groundedness Auditor
            </p>
          </div>
        </div>

        <nav
          aria-label="Primary audit workflow"
          className="flex items-center gap-1.5 rounded-2xl bg-[#F6F5F1] p-1.5 border border-[#E5E7EB]"
        >
          {STEPS.map((step) => {
            const Icon = step.icon;
            const isActive = activeStep === step.id;
            return (
              <button
                key={step.id}
                type="button"
                onClick={() => onSelectStep(step.id)}
                className={`relative flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-semibold transition-colors duration-200 ${
                  isActive
                    ? "text-[#4F46E5]"
                    : "text-[#334155] hover:text-[#0B0F19]"
                }`}
              >
                {isActive && (
                  <motion.span
                    layoutId="verirag-nav-pill"
                    transition={{ type: "spring", stiffness: 380, damping: 32 }}
                    className="absolute inset-0 rounded-xl bg-[#FFFFFF] shadow-[0_1px_3px_rgba(15,23,42,0.08)] border border-[#E5E7EB]"
                  />
                )}
                <Icon className="relative z-10 h-4 w-4" />
                <span className="relative z-10">{step.label}</span>
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
