"use client";

import { useEffect, useRef } from "react";

const GRID_SIZE = 44;
const WARP_RADIUS = 220;
const WARP_STRENGTH = 18;

export function InteractiveGridBackground() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animationFrameId = 0;
    let width = window.innerWidth;
    let height = window.innerHeight;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    const target = { x: width * 0.5, y: height * 0.35, inside: false };
    const current = { x: width * 0.5, y: height * 0.35, intensity: 0 };

    const resize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const handleMouseMove = (e: MouseEvent) => {
      target.x = e.clientX;
      target.y = e.clientY;
      target.inside = true;
    };

    const handleMouseLeave = () => {
      target.inside = false;
    };

    resize();
    window.addEventListener("resize", resize);
    window.addEventListener("mousemove", handleMouseMove, { passive: true });
    document.addEventListener("mouseleave", handleMouseLeave);

    const warpPoint = (gx: number, gy: number): [number, number, number] => {
      const dx = gx - current.x;
      const dy = gy - current.y;
      const dist = Math.hypot(dx, dy);

      if (dist >= WARP_RADIUS || current.intensity <= 0.001) {
        return [gx, gy, 0];
      }

      const norm = 1 - dist / WARP_RADIUS;
      const ease = norm * norm * (3 - 2 * norm);
      const disp = WARP_STRENGTH * ease * current.intensity;

      if (dist < 0.5) {
        return [gx, gy, ease * current.intensity];
      }

      const wx = gx + (dx / dist) * disp;
      const wy = gy + (dy / dist) * disp;
      return [wx, wy, ease * current.intensity];
    };

    const draw = () => {
      // Smoothly interpolate cursor position and active intensity
      current.x += (target.x - current.x) * 0.14;
      current.y += (target.y - current.y) * 0.14;
      const targetIntensity = target.inside ? 1 : 0;
      current.intensity += (targetIntensity - current.intensity) * 0.08;

      ctx.clearRect(0, 0, width, height);

      // Smooth indigo-to-sky radial gradient halo following the cursor
      if (current.intensity > 0.01) {
        const halo = ctx.createRadialGradient(
          current.x,
          current.y,
          0,
          current.x,
          current.y,
          WARP_RADIUS * 1.35
        );
        halo.addColorStop(0, `rgba(79, 70, 229, ${(0.11 * current.intensity).toFixed(4)})`);
        halo.addColorStop(0.45, `rgba(14, 165, 233, ${(0.065 * current.intensity).toFixed(4)})`);
        halo.addColorStop(1, "rgba(246, 245, 241, 0)");
        ctx.fillStyle = halo;
        ctx.beginPath();
        ctx.arc(current.x, current.y, WARP_RADIUS * 1.35, 0, Math.PI * 2);
        ctx.fill();
      }

      const cols = Math.ceil(width / GRID_SIZE) + 2;
      const rows = Math.ceil(height / GRID_SIZE) + 2;

      // Precompute warped grid vertices
      const points: [number, number, number][][] = new Array(rows);
      for (let r = 0; r < rows; r++) {
        const rowArr: [number, number, number][] = new Array(cols);
        const gy = (r - 1) * GRID_SIZE;
        for (let c = 0; c < cols; c++) {
          const gx = (c - 1) * GRID_SIZE;
          rowArr[c] = warpPoint(gx, gy);
        }
        points[r] = rowArr;
      }

      ctx.lineWidth = 1;

      // Draw horizontal & vertical grid segments
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const [x1, y1, e1] = points[r][c];

          if (c + 1 < cols) {
            const [x2, y2, e2] = points[r][c + 1];
            const segEase = Math.max(e1, e2);

            ctx.strokeStyle = "rgba(15, 23, 42, 0.065)";
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();

            if (segEase > 0.01) {
              ctx.strokeStyle = `rgba(79, 70, 229, ${(0.42 * segEase).toFixed(3)})`;
              ctx.beginPath();
              ctx.moveTo(x1, y1);
              ctx.lineTo(x2, y2);
              ctx.stroke();
            }
          }

          if (r + 1 < rows) {
            const [x2, y2, e2] = points[r + 1][c];
            const segEase = Math.max(e1, e2);

            ctx.strokeStyle = "rgba(15, 23, 42, 0.065)";
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();

            if (segEase > 0.01) {
              ctx.strokeStyle = `rgba(79, 70, 229, ${(0.42 * segEase).toFixed(3)})`;
              ctx.beginPath();
              ctx.moveTo(x1, y1);
              ctx.lineTo(x2, y2);
              ctx.stroke();
            }
          }

          // Glowing intersection dots near cursor
          if (e1 > 0.05) {
            ctx.save();
            ctx.shadowBlur = 10 * e1;
            ctx.shadowColor = "rgba(79, 70, 229, 0.75)";
            ctx.fillStyle = `rgba(79, 70, 229, ${(0.85 * e1).toFixed(3)})`;
            ctx.beginPath();
            ctx.arc(x1, y1, 1.4 + e1 * 1.4, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
        }
      }

      animationFrameId = window.requestAnimationFrame(draw);
    };

    animationFrameId = window.requestAnimationFrame(draw);

    return () => {
      window.cancelAnimationFrame(animationFrameId);
      window.removeEventListener("resize", resize);
      window.removeEventListener("mousemove", handleMouseMove);
      document.removeEventListener("mouseleave", handleMouseLeave);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="fixed inset-0 z-0 pointer-events-none bg-[#F6F5F1]"
    />
  );
}
