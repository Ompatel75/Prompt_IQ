import { useEffect, useState } from 'react';
import { Link, NavLink, Outlet, useNavigate } from 'react-router-dom';
import { checkHealth } from '../api/compress';
import { useAuthStore } from '../store/authStore';
import { useThemeStore } from '../store/themeStore';
import { toast } from '../store/toastStore';
import {
  ChatIcon,
  CloseIcon,
  CompressIcon,
  FileIcon,
  HistoryIcon,
  MenuIcon,
  MoonIcon,
  SparkIcon,
  SunIcon,
  UserIcon,
} from './Icons';

const NAV_ITEMS = [
  { to: '/app/compress', label: 'Shorten', icon: CompressIcon },
  { to: '/app/chat', label: 'AI Chat', icon: ChatIcon },
  { to: '/app/files', label: 'Files', icon: FileIcon },
  { to: '/app/history', label: 'History', icon: HistoryIcon },
  { to: '/app/account', label: 'Account', icon: UserIcon },
];

export function Layout() {
  const { user, logout } = useAuthStore();
  const { theme, toggleTheme } = useThemeStore();
  const navigate = useNavigate();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [modelBadge, setModelBadge] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    checkHealth()
      .then(() => {
        if (active) setModelBadge('Connected');
      })
      .catch(() => {
        if (active) setModelBadge('Unavailable');
      });
    return () => {
      active = false;
    };
  }, []);

  const handleLogout = async () => {
    await logout();
    toast.success('Signed out.');
    navigate('/login');
  };

  return (
    <div className="min-h-screen flex bg-brand-bg text-brand-text">
      {/* Mobile sidebar backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/40 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-60 bg-brand-surface border-r border-brand-border flex flex-col transition-transform duration-200 lg:static lg:translate-x-0 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="h-16 px-5 flex items-center justify-between border-b border-brand-border">
          <Link to="/app/compress" className="flex items-center gap-2.5 font-semibold tracking-tight">
            <span className="h-8 w-8 rounded-lg bg-brand-accent text-white flex items-center justify-center shadow-sm">
              <SparkIcon width={16} height={16} />
            </span>
            <span className="text-[15px]">Prompt Compandor</span>
          </Link>
          <button
            type="button"
            onClick={() => setSidebarOpen(false)}
            className="lg:hidden text-brand-muted hover:text-brand-text"
            aria-label="Close navigation"
          >
            <CloseIcon width={18} height={18} />
          </button>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              onClick={() => setSidebarOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-brand-accentSoft text-brand-accent'
                    : 'text-brand-muted hover:text-brand-text hover:bg-brand-surfaceMuted'
                }`
              }
            >
              <Icon width={17} height={17} />
              {label}
            </NavLink>
          ))}
        </nav>

        <div className="p-4 border-t border-brand-border text-xs text-brand-muted">
          <div className="flex items-center gap-2">
            <span
              className={`h-2 w-2 rounded-full ${
                modelBadge === 'Unavailable'
                  ? 'bg-brand-danger'
                  : modelBadge
                    ? 'bg-brand-success'
                    : 'bg-brand-border'
              }`}
            />
            <span>{modelBadge || 'Connecting...'}</span>
          </div>
          {!user && (
            <p className="mt-2 leading-relaxed">
              Try Shorten, AI Chat, and Files without signing in.
            </p>
          )}
        </div>
      </aside>

      {/* Main area */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-16 px-4 sm:px-6 bg-brand-surface/85 backdrop-blur border-b border-brand-border flex items-center justify-between sticky top-0 z-20">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="lg:hidden p-1.5 rounded-lg text-brand-muted hover:text-brand-text hover:bg-brand-surfaceMuted"
              aria-label="Open navigation"
            >
              <MenuIcon width={20} height={20} />
            </button>
            <span className="font-semibold text-sm sm:text-base lg:hidden">
              Prompt Compandor
            </span>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={toggleTheme}
              className="p-2 rounded-xl border border-brand-border text-brand-muted hover:text-brand-text hover:bg-brand-surfaceMuted transition-colors"
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            >
              {theme === 'dark' ? <SunIcon width={16} height={16} /> : <MoonIcon width={16} height={16} />}
            </button>

            {user ? (
              <div className="flex items-center gap-2 pl-2 border-l border-brand-border">
                <Link
                  to="/app/account"
                  className="hidden sm:flex items-center gap-2 text-sm text-brand-text hover:text-brand-accent transition-colors"
                >
                  <span className="h-7 w-7 rounded-full bg-brand-accentSoft text-brand-accent flex items-center justify-center text-xs font-semibold">
                    {user.username.slice(0, 1).toUpperCase()}
                  </span>
                  <span className="max-w-[130px] truncate">{user.username}</span>
                </Link>
                <button
                  type="button"
                  onClick={handleLogout}
                  className="px-3 py-1.5 rounded-lg text-xs font-medium border border-brand-border text-brand-muted hover:text-brand-text hover:bg-brand-surfaceMuted transition-colors"
                >
                  Sign out
                </button>
              </div>
            ) : (
              <Link
                to="/login"
                className="px-3.5 py-1.5 rounded-lg text-xs font-medium bg-brand-accent text-white hover:bg-brand-accentHover transition-colors"
              >
                Sign in
              </Link>
            )}
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
