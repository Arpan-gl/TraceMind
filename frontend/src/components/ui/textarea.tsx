import { forwardRef, type TextareaHTMLAttributes } from "react";

export const Textarea = forwardRef<HTMLTextAreaElement, TextareaHTMLAttributes<HTMLTextAreaElement>>(
  ({ className = "", ...props }, ref) => {
    return (
      <textarea
        {...props}
        ref={ref}
        className={[
          "w-full rounded-xl border border-surface-200 bg-white px-3 py-2 text-sm text-surface-900 transition-all placeholder:text-surface-400 focus:border-brand focus:outline-none focus:ring-2 focus:ring-brand/10 disabled:cursor-not-allowed disabled:opacity-50 resize-none",
          className,
        ]
          .filter(Boolean)
          .join(" ")}
      />
    );
  }
);

Textarea.displayName = "Textarea";

