import { Sparkles, Terminal, Activity } from "lucide-react";
import { AuthPage } from "../components/AuthPage";

export function Intro() {
  return (
    <div className="min-h-screen bg-slate-50 flex flex-col lg:flex-row">
      {/* Left panel - Dark and immersive */}
      <div className="hidden lg:flex w-1/2 flex-col justify-between bg-slate-950 p-12 text-white relative overflow-hidden">
        {/* Glow decoration */}
        <div className="absolute top-[-20%] left-[-20%] w-[80%] h-[80%] rounded-full bg-brand/20 blur-[120px] pointer-events-none" />
        <div className="absolute bottom-[-10%] right-[-10%] w-[60%] h-[60%] rounded-full bg-emerald-500/10 blur-[100px] pointer-events-none" />

        <div className="z-10 flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand/20 text-brand shadow-sm">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
              <path d="M12 2L22 12L12 22L2 12L12 2Z" stroke="currentColor" strokeWidth="2.5" strokeLinejoin="round"/>
              <path d="M12 6L18 12L12 18L6 12L12 6Z" fill="currentColor"/>
            </svg>
          </div>
          <span className="text-lg font-bold tracking-tight">TraceMind</span>
        </div>

        <div className="z-10 max-w-md my-auto space-y-6">
          <h1 className="text-4xl font-bold tracking-tight leading-tight">
            Built to Think.<br />
            Designed to Assist.
          </h1>
          <p className="text-base text-slate-400 leading-relaxed">
            Stream and analyze LLM inference logs, manage your conversations, and inspect engine telemetry in real-time.
          </p>

          <div className="space-y-4 pt-4">
            <div className="flex items-start gap-3">
              <div className="mt-1 flex h-5 w-5 shrink-0 items-center justify-center rounded-lg bg-brand/10 text-brand">
                <Sparkles className="h-3.5 w-3.5" />
              </div>
              <div>
                <h3 className="text-sm font-semibold">Streaming Responses</h3>
                <p className="text-xs text-slate-400 mt-0.5">High-fidelity, real-time response streaming over POST + fetch.</p>
              </div>
            </div>

            <div className="flex items-start gap-3">
              <div className="mt-1 flex h-5 w-5 shrink-0 items-center justify-center rounded-lg bg-brand/10 text-brand">
                <Terminal className="h-3.5 w-3.5" />
              </div>
              <div>
                <h3 className="text-sm font-semibold">Resilient Ingestion Worker</h3>
                <p className="text-xs text-slate-400 mt-0.5">Automated telemetry ingestion with robust retry queues.</p>
              </div>
            </div>

            <div className="flex items-start gap-3">
              <div className="mt-1 flex h-5 w-5 shrink-0 items-center justify-center rounded-lg bg-brand/10 text-brand">
                <Activity className="h-3.5 w-3.5" />
              </div>
              <div>
                <h3 className="text-sm font-semibold">Full Observability</h3>
                <p className="text-xs text-slate-400 mt-0.5">Pre-configured Prometheus metrics and Grafana dashboards.</p>
              </div>
            </div>
          </div>
        </div>

        <div className="z-10 flex items-center gap-4 text-xs text-slate-500">
          <span>© {new Date().getFullYear()} TraceMind AI</span>
          <span>•</span>
          <a href="#" className="hover:underline">Privacy Policy</a>
          <span>•</span>
          <a href="#" className="hover:underline">Terms of Service</a>
        </div>
      </div>

      {/* Right panel - White and clean Auth form container */}
      <div className="flex-1 flex items-center justify-center p-6 sm:p-12 md:p-20 bg-slate-50">
        <div className="w-full max-w-md bg-white border border-surface-200 shadow-xl rounded-2xl p-6 sm:p-8 animate-fade-in">
          {/* Logo on Mobile only */}
          <div className="flex flex-col items-center mb-6 lg:hidden">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-brand/10 text-brand shadow-sm mb-2">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M12 2L22 12L12 22L2 12L12 2Z" stroke="currentColor" strokeWidth="2.5" strokeLinejoin="round"/>
                <path d="M12 6L18 12L12 18L6 12L12 6Z" fill="currentColor"/>
              </svg>
            </div>
            <h1 className="text-xl font-bold tracking-tight text-surface-900">TraceMind</h1>
            <p className="text-xs text-surface-400 mt-1">AI Observability & Chat Assistant</p>
          </div>

          <AuthPage />
        </div>
      </div>
    </div>
  );
}

export default Intro;
