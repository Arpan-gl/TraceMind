import type { ReactNode } from "react";

export function Dialog({ children }: { children: ReactNode }) {
  return (
    <div className="fixed inset-0 z-50 grid place-items-center bg-slate-900/40 backdrop-blur-sm p-4 animate-fade-in">
      <div className="w-full max-w-md bg-white rounded-2xl border border-surface-200 shadow-xl overflow-hidden animate-slide-up">
        {children}
      </div>
    </div>
  );
}

