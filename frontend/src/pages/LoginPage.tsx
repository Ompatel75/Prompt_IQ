import { useState, type FormEvent } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { extractApiError } from '../api/client';
import { Button } from '../components/Button';
import { SparkIcon } from '../components/Icons';
import { useAuthStore } from '../store/authStore';
import { toast } from '../store/toastStore';

interface LocationState {
  from?: { pathname?: string };
}

export function LoginPage() {
  const login = useAuthStore((s) => s.login);
  const navigate = useNavigate();
  const location = useLocation();
  const state = location.state as LocationState | null;
  const redirectTo = state?.from?.pathname || '/app/compress';

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);

    if (!email.trim() || !password) {
      setError('Please enter both your email and password.');
      return;
    }

    setSubmitting(true);
    try {
      await login(email.trim(), password);
      toast.success('Welcome back!');
      navigate(redirectTo, { replace: true });
    } catch (err) {
      const msg = extractApiError(err);
      setError(msg);
      toast.error(msg);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-brand-bg text-brand-text flex items-center justify-center px-4 py-12">
      <div className="w-full max-w-md">
        <div className="text-center mb-8">
          <Link to="/app/compress" className="inline-flex items-center gap-2.5 font-semibold text-lg">
            <span className="h-10 w-10 rounded-xl bg-brand-accent text-white flex items-center justify-center shadow-sm">
              <SparkIcon width={18} height={18} />
            </span>
            <span>Prompt Compandor</span>
          </Link>
          <p className="mt-2 text-sm text-brand-muted">
            Sign in to save your shortened prompts and past chats.
          </p>
        </div>

        <div className="card p-6 sm:p-8">
          <h1 className="text-xl font-semibold tracking-tight">Sign in</h1>

          {error && (
            <div
              role="alert"
              className="mt-4 rounded-xl border border-brand-danger/30 bg-brand-dangerSoft px-4 py-3 text-sm text-brand-danger"
            >
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="mt-6 space-y-4">
            <div>
              <label htmlFor="login-email" className="block text-sm font-medium mb-1.5">
                Email
              </label>
              <input
                id="login-email"
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                className="w-full rounded-xl border border-brand-border bg-brand-bg px-3.5 py-2.5 text-sm text-brand-text placeholder:text-brand-muted focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
              />
            </div>

            <div>
              <label htmlFor="login-password" className="block text-sm font-medium mb-1.5">
                Password
              </label>
              <input
                id="login-password"
                type="password"
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                className="w-full rounded-xl border border-brand-border bg-brand-bg px-3.5 py-2.5 text-sm text-brand-text placeholder:text-brand-muted focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
              />
            </div>

            <Button type="submit" size="lg" loading={submitting} className="w-full mt-2">
              Sign in
            </Button>
          </form>

          <div className="mt-6 text-center text-sm text-brand-muted space-y-2">
            <p>
              Don&apos;t have an account?{' '}
              <Link to="/register" className="font-medium text-brand-accent hover:underline">
                Create one
              </Link>
            </p>
            <p>
              <Link to="/app/compress" className="text-xs hover:text-brand-text transition-colors">
                Continue as guest
              </Link>
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
