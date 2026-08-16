import { lazy, Suspense } from 'react'
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { ConfigProvider, App as AntApp, theme } from 'antd'
import zhCN from 'antd/locale/zh_CN'
import AppLayout from './components/AppLayout'
import ErrorBoundary from './components/ErrorBoundary'
import { useAuthStore } from './stores/authStore'

const LoginPage = lazy(() => import('./pages/LoginPage'))
const ChatPage = lazy(() => import('./pages/Chat'))
const KnowledgeBasePage = lazy(() => import('./pages/KnowledgeBase'))
const FeedbackPage = lazy(() => import('./pages/Feedback'))
const EvaluationPage = lazy(() => import('./pages/Evaluation'))
const VectorMonitorPage = lazy(() => import('./pages/VectorMonitor'))
const ObservabilityPage = lazy(() => import('./pages/Observability'))

function RequireAuth({ children }: { children: React.ReactNode }) {
  const { isAuthenticated } = useAuthStore()
  if (!isAuthenticated) return <Navigate to="/login" replace />
  return <>{children}</>
}

export default function App() {
  return (
    <ConfigProvider
      locale={zhCN}
      theme={{
        algorithm: theme.defaultAlgorithm,
        token: {
          colorPrimary: '#1677ff',
          borderRadius: 6,
        },
      }}
    >
      <AntApp>
        <BrowserRouter>
          <ErrorBoundary>
            <Suspense fallback={null}>
              <Routes>
              <Route path="/login" element={<LoginPage />} />
              <Route
                element={
                  <RequireAuth>
                    <AppLayout />
                  </RequireAuth>
                }
              >
                <Route path="/chat" element={<ChatPage />} />
                <Route path="/kb" element={<KnowledgeBasePage />} />
                <Route path="/feedback" element={<FeedbackPage />} />
                <Route path="/evaluation" element={<EvaluationPage />} />
                <Route path="/dashboard" element={<Navigate to="/observability" replace />} />
                <Route path="/vectors" element={<VectorMonitorPage />} />
                <Route path="/observability" element={<ObservabilityPage />} />
              </Route>
              <Route path="*" element={<Navigate to="/chat" replace />} />
              </Routes>
            </Suspense>
          </ErrorBoundary>
        </BrowserRouter>
      </AntApp>
    </ConfigProvider>
  )
}
