"use client";

import { motion, type HTMLMotionProps } from "framer-motion";
import { Loader2 } from "lucide-react";
import type { ReactNode } from "react";

interface TactileButtonProps extends Omit<HTMLMotionProps<"button">, "children"> {
  children: ReactNode;
  variant?: "primary" | "secondary";
  loading?: boolean;
  pill?: boolean;
}

export function TactileButton({
  children,
  variant = "primary",
  loading = false,
  pill = false,
  disabled,
  className = "",
  ...rest
}: TactileButtonProps) {
  const isDisabled = disabled || loading;

  const shapeClass = pill ? "rounded-full" : "rounded-xl";
  const variantClass =
    variant === "primary"
      ? "bg-[#4F46E5] hover:bg-[#4338CA] text-[#FFFFFF] border border-[#4338CA] shadow-[inset_0_1px_0_rgba(255,255,255,0.22),0_2px_8px_rgba(79,70,229,0.25)] hover:shadow-[inset_0_1px_0_rgba(255,255,255,0.28),0_6px_18px_rgba(79,70,229,0.32)]"
      : "bg-[#FFFFFF] text-[#0B0F19] hover:bg-[#F8FAFC] border border-[#E5E7EB] shadow-[inset_0_1px_0_rgba(255,255,255,0.9),0_1px_3px_rgba(15,23,42,0.06)] hover:shadow-[0_4px_12px_rgba(15,23,42,0.08)] hover:border-[#CBD5E1]";

  return (
    <motion.button
      whileHover={isDisabled ? undefined : { y: -2 }}
      whileTap={isDisabled ? undefined : { scale: 0.97 }}
      transition={{ duration: 0.16, ease: "easeOut" }}
      disabled={isDisabled}
      className={`inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-semibold transition-colors duration-200 disabled:opacity-50 disabled:cursor-not-allowed ${shapeClass} ${variantClass} ${className}`}
      {...rest}
    >
      {loading && <Loader2 className="h-4 w-4 animate-spin" />}
      {children}
    </motion.button>
  );
}
