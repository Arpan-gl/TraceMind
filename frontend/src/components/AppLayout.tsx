import { useState } from "react";
import { Menu, X } from "lucide-react";
import { ConversationSidebar } from "./ConversationSidebar";
import { ChatWindow } from "./ChatWindow";

export function AppLayout() {
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);

  return (
    <main className="flex h-screen w-screen overflow-hidden bg-surface-50 relative">
      {/* Mobile Header */}
      <div className="flex w-full items-center justify-between border-b border-surface-200 bg-white px-4 py-3 text-surface-900 lg:hidden fixed top-0 left-0 right-0 z-20 h-14 shadow-sm">
        <button
          onClick={() => setIsSidebarOpen(!isSidebarOpen)}
          className="p-1 rounded-lg text-surface-500 hover:text-surface-800 hover:bg-surface-100 transition-colors"
          aria-label={isSidebarOpen ? "Close sidebar" : "Open sidebar"}
        >
          {isSidebarOpen ? <X className="h-6 w-6" /> : <Menu className="h-6 w-6" />}
        </button>
        <span className="text-sm font-bold tracking-tight text-surface-900 flex items-center gap-1.5">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" className="text-brand">
            <path d="M12 2L22 12L12 22L2 12L12 2Z" stroke="currentColor" strokeWidth="2.5" strokeLinejoin="round"/>
            <path d="M12 6L18 12L12 18L6 12L12 6Z" fill="currentColor"/>
          </svg>
          TraceMind
        </span>
        <div className="w-8" /> {/* Spacer to keep title centered */}
      </div>

      {/* Sidebar Drawer on mobile / standard on desktop */}
      <div
        className={[
          "fixed inset-y-0 left-0 z-30 transform lg:relative lg:translate-x-0 transition-transform duration-300 ease-in-out lg:z-10",
          isSidebarOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0",
        ].join(" ")}
      >
        <ConversationSidebar />
      </div>

      {/* Backdrop for mobile drawer */}
      {isSidebarOpen ? (
        <div
          onClick={() => setIsSidebarOpen(false)}
          className="fixed inset-0 z-20 bg-slate-900/40 backdrop-blur-sm lg:hidden transition-opacity"
        />
      ) : null}

      {/* Chat Window container */}
      <div className="flex-1 flex flex-col h-full overflow-hidden pt-14 lg:pt-0">
        <ChatWindow />
      </div>
    </main>
  );
}
