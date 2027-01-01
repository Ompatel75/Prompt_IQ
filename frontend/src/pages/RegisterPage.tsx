import { useState, type FormEvent } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { extractApiError } from '../api/client';
import { Button } from '../components/Button';
import { SparkIcon } from '../components/Icons';
import { useAuthStore } from '../store/authStore';
import { toast } from '../store/toastStore';

export function RegisterPage() {
  const register = useAuthStore((s) => s.register);
  const navigate = useNavigate();

  const [email, setEmail] = useState('');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);

    if (!email.trim() || !username.trim() || !password) {
      setError('All fields are required.');
      return;
    }

    setSubmitting(true);
    try {
      await register(email.trim(), username.trim(), password);
      toast.success('Account created!');
      navigate('/app/compress', { replace: true });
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
            Create an account to keep your saved prompts and chats private.
          </p>
        </div>

        <div className="card p-6 sm:p-8">
          <h1 className="text-xl font-semibold tracking-tight">Create account</h1>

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
              <label htmlFor="register-email" className="block text-sm font-medium mb-1.5">
                Email
              </label>
              <input
                id="register-email"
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
              <label htmlFor="register-username" className="block text-sm font-medium mb-1.5">
                Username
              </label>
              <input
                id="register-username"
                type="text"
                autoComplete="username"
                required
                minLength={3}
                maxLength={32}
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="alex_dev"
                className="w-full rounded-xl border border-brand-border bg-brand-bg px-3.5 py-2.5 text-sm text-brand-text placeholder:text-brand-muted focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
              />
              <p className="mt-1 text-xs text-brand-muted">
                3–32 characters: letters, numbers, <code>_</code>, <code>.</code>, or <code>-</code>.
              </p>
            </div>

            <div>
              <label htmlFor="register-password" className="block text-sm font-medium mb-1.5">
                Password
              </label>
              <input
                id="register-password"
                type="password"
                autoComplete="new-password"
                required
                minLength={8}
                maxLength={72}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                className="w-full rounded-xl border border-brand-border bg-brand-bg px-3.5 py-2.5 text-sm text-brand-text placeholder:text-brand-muted focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
              />
              <p className="mt-1.5 text-xs text-brand-muted">
                8–72 characters with uppercase, lowercase, a digit, and a special character.
              </p>
            </div>

            <Button type="submit" size="lg" loading={submitting} className="w-full mt-2">
              Create account
            </Button>
          </form>

          <div className="mt-6 text-center text-sm text-brand-muted space-y-2">
            <p>
              Already have an account?{' '}
              <Link to="/login" className="font-medium text-brand-accent hover:underline">
                Sign in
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
