import { useEffect, useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { changePassword, fetchCurrentUser } from '../api/auth';
import { extractApiError } from '../api/client';
import { Button } from '../components/Button';
import { useAuthStore } from '../store/authStore';
import { toast } from '../store/toastStore';
import type { UserResponse } from '../types/api';

function formatDate(iso: string | null): string {
  if (!iso) return '—';
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

export function AccountPage() {
  const { user, logoutAll, forceClear } = useAuthStore();
  const navigate = useNavigate();

  const [profile, setProfile] = useState<UserResponse | null>(user);
  const [loadingProfile, setLoadingProfile] = useState(false);

  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [pwError, setPwError] = useState<string | null>(null);
  const [changingPw, setChangingPw] = useState(false);
  const [loggingOutAll, setLoggingOutAll] = useState(false);

  useEffect(() => {
    let active = true;
    setLoadingProfile(true);
    fetchCurrentUser()
      .then((u) => {
        if (active) setProfile(u);
      })
      .catch((err) => {
        if (active) toast.error(extractApiError(err));
      })
      .finally(() => {
        if (active) setLoadingProfile(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleChangePassword = async (e: FormEvent) => {
    e.preventDefault();
    setPwError(null);

    if (!currentPassword || !newPassword) {
      setPwError('Both current and new passwords are required.');
      return;
    }

    setChangingPw(true);
    try {
      const res = await changePassword({
        current_password: currentPassword,
        new_password: newPassword,
      });
      toast.success(res.message || 'Password updated. Please sign in again.');
      forceClear();
      navigate('/login', { replace: true });
    } catch (err) {
      const msg = extractApiError(err);
      setPwError(msg);
      toast.error(msg);
    } finally {
      setChangingPw(false);
    }
  };

  const handleLogoutAll = async () => {
    setLoggingOutAll(true);
    try {
      await logoutAll();
      toast.success('Signed out on all devices.');
      navigate('/login', { replace: true });
    } catch (err) {
      toast.error(extractApiError(err));
    } finally {
      setLoggingOutAll(false);
    }
  };

  return (
    <div className="space-y-6 max-w-3xl">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Account</h1>
        <p className="mt-1 text-sm text-brand-muted">
          Manage your profile, password, and signed-in devices.
        </p>
      </div>

      {/* Profile card */}
      <section className="card p-5 sm:p-6 space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold">Profile</h2>
          {profile && (
            <span
              className={`text-xs font-medium px-2.5 py-0.5 rounded-full ${
                profile.is_active
                  ? 'bg-brand-successSoft text-brand-success'
                  : 'bg-brand-dangerSoft text-brand-danger'
              }`}
            >
              {profile.is_active ? 'Active' : 'Inactive'}
            </span>
          )}
        </div>

        {loadingProfile && !profile ? (
          <div className="text-sm text-brand-muted">Loading profile...</div>
        ) : profile ? (
          <dl className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-sm">
            <div className="rounded-xl border border-brand-border bg-brand-surfaceMuted px-4 py-3">
              <dt className="text-xs text-brand-muted">Username</dt>
              <dd className="mt-0.5 font-medium">{profile.username}</dd>
            </div>
            <div className="rounded-xl border border-brand-border bg-brand-surfaceMuted px-4 py-3">
              <dt className="text-xs text-brand-muted">Email</dt>
              <dd className="mt-0.5 font-medium break-all">{profile.email}</dd>
            </div>
            <div className="rounded-xl border border-brand-border bg-brand-surfaceMuted px-4 py-3">
              <dt className="text-xs text-brand-muted">Member since</dt>
              <dd className="mt-0.5 font-medium">{formatDate(profile.created_at)}</dd>
            </div>
            <div className="rounded-xl border border-brand-border bg-brand-surfaceMuted px-4 py-3">
              <dt className="text-xs text-brand-muted">Last sign-in</dt>
              <dd className="mt-0.5 font-medium">{formatDate(profile.last_login_at)}</dd>
            </div>
          </dl>
        ) : null}
      </section>

      {/* Change password */}
      <section className="card p-5 sm:p-6 space-y-4">
        <div>
          <h2 className="text-base font-semibold">Change Password</h2>
          <p className="mt-0.5 text-xs text-brand-muted">
            After changing your password, you will be asked to sign in again.
          </p>
        </div>

        {pwError && (
          <div
            role="alert"
            className="rounded-xl border border-brand-danger/30 bg-brand-dangerSoft px-4 py-3 text-sm text-brand-danger"
          >
            {pwError}
          </div>
        )}

        <form onSubmit={handleChangePassword} className="space-y-4 max-w-md">
          <div>
            <label htmlFor="acc-current-pw" className="block text-sm font-medium mb-1.5">
              Current password
            </label>
            <input
              id="acc-current-pw"
              type="password"
              autoComplete="current-password"
              required
              value={currentPassword}
              onChange={(e) => setCurrentPassword(e.target.value)}
              className="w-full rounded-xl border border-brand-border bg-brand-bg px-3.5 py-2.5 text-sm text-brand-text focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
            />
          </div>

          <div>
            <label htmlFor="acc-new-pw" className="block text-sm font-medium mb-1.5">
              New password
            </label>
            <input
              id="acc-new-pw"
              type="password"
              autoComplete="new-password"
              required
              minLength={8}
              maxLength={72}
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              className="w-full rounded-xl border border-brand-border bg-brand-bg px-3.5 py-2.5 text-sm text-brand-text focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
            />
            <p className="mt-1 text-xs text-brand-muted">
              8–72 characters with uppercase, lowercase, a digit, and a special character.
            </p>
          </div>

          <Button type="submit" loading={changingPw}>
            Update password
          </Button>
        </form>
      </section>

      {/* Devices */}
      <section className="card p-5 sm:p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold">Signed-in Devices</h2>
          <p className="mt-0.5 text-xs text-brand-muted">
            Sign out from every device where your account is open.
          </p>
        </div>
        <Button variant="danger" loading={loggingOutAll} onClick={handleLogoutAll}>
          Sign out everywhere
        </Button>
      </section>
    </div>
  );
}
