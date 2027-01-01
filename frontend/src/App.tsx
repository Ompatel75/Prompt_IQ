import { useEffect } from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { ProtectedRoute } from './components/ProtectedRoute';
import { ToastContainer } from './components/ToastContainer';
import { AccountPage } from './pages/AccountPage';
import { ChatPage } from './pages/ChatPage';
import { CompressPage } from './pages/CompressPage';
import { FilesPage } from './pages/FilesPage';
import { HistoryPage } from './pages/HistoryPage';
import { LoginPage } from './pages/LoginPage';
import { RegisterPage } from './pages/RegisterPage';
import { useAuthStore } from './store/authStore';
import { useThemeStore } from './store/themeStore';

export function App() {
  const initialize = useAuthStore((s) => s.initialize);
  // Ensure stored/preferred theme class is applied on initial load across all routes.
  useThemeStore((s) => s.theme);

  useEffect(() => {
    initialize();
  }, [initialize]);

  return (
    <>
      <Routes>
        <Route path="/" element={<Navigate to="/app/compress" replace />} />
        <Route path="/login" element={<LoginPage />} />
        <Route path="/register" element={<RegisterPage />} />

        <Route path="/app" element={<Layout />}>
          <Route index element={<Navigate to="/app/compress" replace />} />
          <Route path="compress" element={<CompressPage />} />
          <Route path="chat" element={<ChatPage />} />
          <Route path="files" element={<FilesPage />} />
          <Route
            path="history"
            element={
              <ProtectedRoute>
                <HistoryPage />
              </ProtectedRoute>
            }
          />
          <Route
            path="account"
            element={
              <ProtectedRoute>
                <AccountPage />
              </ProtectedRoute>
            }
          />
        </Route>

        <Route path="*" element={<Navigate to="/app/compress" replace />} />
      </Routes>

      <ToastContainer />
    </>
  );
}

export default App;
