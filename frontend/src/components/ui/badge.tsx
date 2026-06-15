import type { HTMLAttributes } from "react";

interface BadgeProps extends HTMLAttributes<HTMLSpanElement> {
  variant?: "primary" | "secondary" | "success" | "danger" | "warning";
}

export function Badge({ variant = "primary", className = "", ...props }: BadgeProps) {
  const baseStyle = "inline-flex items-center rounded-full px-2 py-0.5 text-xs font-semibold select-none";
  
  const variants = {
    primary: "bg-brand-50 text-brand-700 border border-brand-100",
    secondary: "bg-surface-100 text-surface-700 border border-surface-200",
    success: "bg-green-50 text-green-700 border border-green-100",
    danger: "bg-red-50 text-red-700 border border-red-100",
    warning: "bg-yellow-50 text-yellow-700 border border-yellow-100",
  };

  return (
    <span
      {...props}
      className={[baseStyle, variants[variant], className].filter(Boolean).join(" ")}
    />
  );
}

