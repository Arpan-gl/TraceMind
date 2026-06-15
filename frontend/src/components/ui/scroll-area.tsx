import type { HTMLAttributes } from "react";

export function ScrollArea({ className = "", ...props }: HTMLAttributes<HTMLDivElement>) {
  return <div {...props} className={["overflow-y-auto overflow-x-hidden h-full scroll-smooth", className].filter(Boolean).join(" ")} />;
}

