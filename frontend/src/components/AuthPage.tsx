import { useState, type FormEvent } from "react";
import { ArrowRight, Lock, Mail, Loader2 } from "lucide-react";

import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { useAppContext } from "../state/app-context";

export function AuthPage() {
  const { authMode, setAuthMode, signIn, registerAccount, setError, error } = useAppContext();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      if (authMode === "login") {
        await signIn(email, password);
      } else {
        await registerAccount(email, password);
      }
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : "Authentication failed");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="w-full">
      <div className="text-center lg:text-left mb-6">
        <h2 className="text-2xl font-bold tracking-tight text-surface-900">
          {authMode === "login" ? "Sign in to TraceMind" : "Create your account"}
        </h2>
        <p className="text-xs text-surface-500 mt-1.5 leading-relaxed">
          {authMode === "login"
            ? "Welcome back! Please enter your details to access your chats."
            : "Get started today. Setup your secure credentials below."}
        </p>
      </div>

      <form onSubmit={handleSubmit} className="space-y-4">
        {/* Email Field */}
        <div className="space-y-1.5">
          <label className="text-[10px] font-bold uppercase tracking-wider text-surface-400 block pl-0.5">
            Email Address
          </label>
          <div className="relative">
            <Mail className="absolute left-3 top-2.5 h-4 w-4 text-surface-400" />
            <Input
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              placeholder="name@example.com"
              type="email"
              className="pl-9"
              required
              disabled={submitting}
            />
          </div>
        </div>

        {/* Password Field */}
        <div className="space-y-1.5">
          <label className="text-[10px] font-bold uppercase tracking-wider text-surface-400 block pl-0.5">
            Password
          </label>
          <div className="relative">
            <Lock className="absolute left-3 top-2.5 h-4 w-4 text-surface-400" />
            <Input
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              placeholder="••••••••"
              type="password"
              className="pl-9"
              required
              disabled={submitting}
            />
          </div>
        </div>

        {error ? (
          <div className="rounded-xl border border-red-100 bg-red-50 p-3 text-xs text-red-600 leading-normal animate-fade-in">
            {error}
          </div>
        ) : null}

        <div className="pt-2">
          <Button
            type="submit"
            disabled={submitting || !email || !password}
            className="w-full flex items-center justify-center gap-2 py-2.5 font-bold uppercase tracking-wider text-xs"
          >
            {submitting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <>
                {authMode === "login" ? "Sign In" : "Register"}
                <ArrowRight className="h-4 w-4" />
              </>
            )}
          </Button>
        </div>

        <div className="text-center pt-2">
          <button
            type="button"
            onClick={() => {
              setAuthMode(authMode === "login" ? "register" : "login");
              setError(null);
            }}
            className="text-xs text-brand font-semibold hover:underline"
            disabled={submitting}
          >
            {authMode === "login" ? "New to TraceMind? Create account" : "Already have an account? Sign in"}
          </button>
        </div>
      </form>
    </div>
  );
}
