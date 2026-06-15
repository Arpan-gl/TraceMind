import React from "react";

export function Skeleton({ className = "", ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={["animate-pulse rounded-xl bg-surface-200", className].filter(Boolean).join(" ")}
      {...props}
    />
  );
}

