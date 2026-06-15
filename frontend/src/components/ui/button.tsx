import type { ButtonHTMLAttributes } from "react";

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "outline" | "ghost" | "danger";
  size?: "sm" | "md" | "lg" | "icon";
}

export function Button({ variant = "primary", size = "md", className = "", ...props }: ButtonProps) {
  const baseStyle = "inline-flex items-center justify-center font-medium rounded-xl transition-all duration-200 active:scale-95 disabled:pointer-events-none disabled:opacity-50 select-none";
  
  const variants = {
    primary: "bg-brand text-white hover:bg-brand-600 shadow-sm shadow-brand/10",
    secondary: "bg-surface-100 text-surface-800 hover:bg-surface-200",
    outline: "border border-surface-200 bg-white text-surface-700 hover:bg-surface-50 hover:text-surface-900",
    ghost: "text-surface-600 hover:bg-surface-100 hover:text-surface-900",
    danger: "bg-red-500 text-white hover:bg-red-600 shadow-sm shadow-red-500/10",
  };

  const sizes = {
    sm: "px-3 py-1.5 text-xs",
    md: "px-4 py-2 text-sm",
    lg: "px-5 py-2.5 text-base",
    icon: "h-9 w-9 p-0 flex items-center justify-center rounded-xl",
  };

  const combinedClass = [baseStyle, variants[variant], sizes[size], className].filter(Boolean).join(" ");

  return <button {...props} className={combinedClass} />;
}

