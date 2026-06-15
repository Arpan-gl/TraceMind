import { useState } from "react";
import { Trash2, LogOut, Plus, Search, MessageSquare, Settings, HelpCircle } from "lucide-react";

import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Dialog } from "./ui/dialog";
import { ScrollArea } from "./ui/scroll-area";
import { Skeleton } from "./ui/skeleton";
import { Tooltip } from "./ui/tooltip";
import { formatRelativeTime, getTimeGroup } from "../lib/time";
import { useAppContext } from "../state/app-context";

export function ConversationSidebar() {
  const {
    conversations,
    activeConversationId,
    loadingConversations,
    error,
    searchQuery,
    setSearchQuery,
    startConversation,
    openConversation,
    removeConversation,
    signOut,
  } = useAppContext();
  
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null);

  const pendingConversation = conversations.find((conversation) => conversation.id === pendingDeleteId) ?? null;

  async function confirmDelete(): Promise<void> {
    if (!pendingDeleteId) {
      return;
    }
    await removeConversation(pendingDeleteId);
    setPendingDeleteId(null);
  }

  // Filter conversations based on search query
  const filteredConversations = conversations.filter((conversation) =>
    conversation.title.toLowerCase().includes(searchQuery.toLowerCase())
  );

  // Group conversations
  const grouped = filteredConversations.reduce(
    (acc, conv) => {
      const group = getTimeGroup(conv.updated_at);
      acc[group].push(conv);
      return acc;
    },
    { Today: [], Yesterday: [], Earlier: [] } as Record<"Today" | "Yesterday" | "Earlier", typeof conversations>
  );

  const renderGroup = (title: string, list: typeof conversations) => {
    if (list.length === 0) return null;
    return (
      <div className="space-y-1 mb-4">
        <h4 className="px-3 text-xs font-semibold text-surface-400 uppercase tracking-wider mb-2">
          {title}
        </h4>
        <div className="space-y-0.5">
          {list.map((conversation) => {
            const isActive = activeConversationId === conversation.id;
            return (
              <div
                key={conversation.id}
                className={[
                  "group relative flex items-center justify-between rounded-xl px-3 py-2.5 transition-all duration-150",
                  isActive
                    ? "bg-brand-50/70 text-brand-900 border-l-4 border-brand pl-2"
                    : "text-surface-700 hover:bg-surface-50 hover:text-surface-900",
                ].join(" ")}
              >
                <button
                  type="button"
                  onClick={() => void openConversation(conversation.id)}
                  className="min-w-0 flex-1 text-left flex items-center gap-2.5"
                >
                  <MessageSquare className={`h-4.5 w-4.5 shrink-0 ${isActive ? "text-brand" : "text-surface-400"}`} />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm font-medium leading-5">
                      {conversation.title}
                    </div>
                    <div className="text-[10px] text-surface-400 mt-0.5">
                      {formatRelativeTime(conversation.updated_at)}
                    </div>
                  </div>
                </button>
                <div className="opacity-0 group-hover:opacity-100 transition-opacity duration-150 shrink-0 ml-1">
                  <Tooltip>
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      className="h-7 w-7 text-surface-400 hover:text-red-500 hover:bg-red-50 rounded-lg"
                      onClick={() => setPendingDeleteId(conversation.id)}
                      aria-label={`Delete ${conversation.title}`}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </Button>
                  </Tooltip>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  return (
    <aside className="flex w-full shrink-0 flex-col border-r border-surface-200 bg-white text-surface-900 lg:w-72 h-full">
      {/* Header and Brand */}
      <div className="p-4 border-b border-surface-100">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-brand/10 text-brand shadow-sm">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M12 2L22 12L12 22L2 12L12 2Z" stroke="currentColor" strokeWidth="2.5" strokeLinejoin="round"/>
                <path d="M12 6L18 12L12 18L6 12L12 6Z" fill="currentColor"/>
              </svg>
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-surface-900 leading-none">TraceMind</h1>
              <span className="text-[10px] font-medium text-surface-400">v1.0.0</span>
            </div>
          </div>
          <Badge variant="primary" className="font-semibold px-2 py-0.5">
            {conversations.length} {conversations.length === 1 ? "chat" : "chats"}
          </Badge>
        </div>

        {/* Action Button */}
        <div className="mt-4">
          <Button
            type="button"
            onClick={() => void startConversation()}
            disabled={loadingConversations}
            className="w-full flex items-center justify-center gap-2"
          >
            <Plus className="h-4 w-4" />
            New Chat
          </Button>
        </div>

        {/* Search Bar */}
        <div className="relative mt-3">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-surface-400" />
          <input
            type="text"
            placeholder="Search conversations..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full rounded-xl border border-surface-200 bg-surface-50 pl-9 pr-4 py-2 text-xs text-surface-800 transition-all placeholder:text-surface-400 focus:border-brand focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand/10"
          />
        </div>

        {error ? (
          <p className="mt-3 rounded-xl border border-red-100 bg-red-50 px-3 py-2 text-xs text-red-600">
            {error}
          </p>
        ) : null}
      </div>

      {/* Main Conversation List */}
      <div className="flex-1 overflow-hidden px-2 py-3">
        <ScrollArea className="h-full pr-1">
          {loadingConversations ? (
            <div className="space-y-3 p-2">
              <Skeleton className="h-11 w-full" />
              <Skeleton className="h-11 w-full" />
              <Skeleton className="h-11 w-full" />
            </div>
          ) : filteredConversations.length === 0 ? (
            <div className="rounded-xl border border-dashed border-surface-200 p-4 text-center text-xs text-surface-400">
              {searchQuery ? "No matching conversations found." : "No conversations yet."}
            </div>
          ) : (
            <div className="space-y-1">
              {renderGroup("Today", grouped.Today)}
              {renderGroup("Yesterday", grouped.Yesterday)}
              {renderGroup("Earlier", grouped.Earlier)}
            </div>
          )}
        </ScrollArea>
      </div>

      {/* Footer / User Profile section */}
      <div className="mt-auto border-t border-surface-100 bg-surface-50/50 p-4">
        {/* Support Options */}
        <div className="flex flex-col gap-1 mb-3">
          <button className="flex items-center gap-2.5 text-xs text-surface-500 hover:text-surface-800 p-1.5 rounded-lg hover:bg-surface-50 transition-colors w-full text-left">
            <HelpCircle className="h-4 w-4 text-surface-400" />
            <span>Help & Feedback</span>
          </button>
          <button className="flex items-center gap-2.5 text-xs text-surface-500 hover:text-surface-800 p-1.5 rounded-lg hover:bg-surface-50 transition-colors w-full text-left">
            <Settings className="h-4 w-4 text-surface-400" />
            <span>Settings</span>
          </button>
        </div>

        {/* User Info & Logout */}
        <div className="flex items-center gap-3 pt-3 border-t border-surface-100">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-tr from-brand to-brand-400 text-white font-semibold shadow-sm select-none text-sm">
            U
          </div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-xs font-semibold text-surface-800 leading-tight">User Session</div>
            <div className="truncate text-[10px] text-surface-400">Online</div>
          </div>
          <Button
            variant="ghost"
            size="icon"
            onClick={signOut}
            title="Sign Out"
            className="h-8 w-8 text-surface-400 hover:text-red-500 hover:bg-red-50 shrink-0"
          >
            <LogOut className="h-4 w-4" />
          </Button>
        </div>
      </div>

      {/* Confirm Delete Dialog */}
      {pendingConversation ? (
        <Dialog>
          <div className="p-6">
            <h3 className="text-base font-bold text-surface-900">Delete conversation?</h3>
            <p className="mt-2 text-xs text-surface-500 leading-relaxed">
              This will permanently delete "{pendingConversation.title}". This action cannot be undone.
            </p>
            <div className="mt-6 flex items-center justify-end gap-2.5">
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => setPendingDeleteId(null)}
              >
                Cancel
              </Button>
              <Button
                type="button"
                variant="danger"
                size="sm"
                onClick={() => void confirmDelete()}
              >
                Delete
              </Button>
            </div>
          </div>
        </Dialog>
      ) : null}
    </aside>
  );
}
