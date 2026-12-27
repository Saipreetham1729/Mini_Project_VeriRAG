"use client";

import type { MouseEvent, ReactNode } from "react";
import { motion, useMotionTemplate, useMotionValue } from "framer-motion";

interface EditorialCardProps {
  children: ReactNode;
  className?: string;
  paddingClassName?: string;
  delay?: number;
  hoverLift?: boolean;
}

export function EditorialCard({
  children,
  className = "",
  paddingClassName = "p-8",
  delay = 0,
  hoverLift = false,
}: EditorialCardProps) {
  const mouseX = useMotionValue(-300);
  const mouseY = useMotionValue(-300);

  const handleMouseMove = (e: MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    mouseX.set(e.clientX - rect.left);
    mouseY.set(e.clientY - rect.top);
  };

  const borderGlow = useMotionTemplate`radial-gradient(280px circle at ${mouseX}px ${mouseY}px, rgba(79, 70, 229, 0.55), rgba(245, 158, 11, 0.25) 45%, transparent 75%)`;

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, delay, ease: "easeOut" }}
      whileHover={hoverLift ? { y: -2 } : undefined}
      onMouseMove={handleMouseMove}
      className="group relative rounded-2xl p-[1px] bg-[#E5E7EB] shadow-[0_1px_2px_rgba(0,0,0,0.04),0_12px_32px_rgba(15,23,42,0.06)] transition-shadow duration-300 hover:shadow-[0_2px_6px_rgba(0,0,0,0.05),0_18px_40px_rgba(15,23,42,0.08)]"
    >
      {/* Cursor-reactive 1px specular border glow */}
      <motion.div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 rounded-2xl opacity-0 transition-opacity duration-300 group-hover:opacity-100"
        style={{ background: borderGlow }}
      />

      {/* Solid #FFFFFF editorial surface */}
      <div
        className={`relative h-full w-full rounded-[15px] bg-[#FFFFFF] ${paddingClassName} ${className}`}
      >
        {children}
      </div>
    </motion.div>
  );
}
