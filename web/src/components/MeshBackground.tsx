"use client";

import { useEffect } from "react";
import { motion, useMotionTemplate, useMotionValue, useSpring } from "framer-motion";

export function MeshBackground() {
  const mouseX = useMotionValue(-500);
  const mouseY = useMotionValue(-500);

  const smoothX = useSpring(mouseX, { stiffness: 110, damping: 26, mass: 0.65 });
  const smoothY = useSpring(mouseY, { stiffness: 110, damping: 26, mass: 0.65 });

  useEffect(() => {
    const handleMove = (e: MouseEvent) => {
      mouseX.set(e.clientX);
      mouseY.set(e.clientY);
    };
    window.addEventListener("mousemove", handleMove, { passive: true });
    return () => window.removeEventListener("mousemove", handleMove);
  }, [mouseX, mouseY]);

  const cursorSpotlight = useMotionTemplate`radial-gradient(450px circle at ${smoothX}px ${smoothY}px, rgba(99, 102, 241, 0.08), rgba(245, 158, 11, 0.05) 48%, transparent 78%)`;

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 -z-10 overflow-hidden bg-[#F6F5F1]"
    >
      {/* Subtle animated architectural dot-grid overlay */}
      <motion.div
        animate={{ backgroundPosition: ["0px 0px", "24px 24px"] }}
        transition={{ duration: 28, repeat: Infinity, ease: "linear" }}
        className="absolute inset-0 opacity-60"
        style={{
          backgroundImage:
            "radial-gradient(rgba(15, 23, 42, 0.09) 1px, transparent 1px)",
          backgroundSize: "24px 24px",
        }}
      />

      {/* Silky 450px cursor-responsive radial spotlight */}
      <motion.div
        className="absolute inset-0"
        style={{ background: cursorSpotlight }}
      />
    </div>
  );
}
