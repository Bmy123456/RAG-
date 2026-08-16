import { useState, useEffect } from 'react'
import { Outlet, useNavigate, useLocation } from 'react-router-dom'
import { Layout, Menu, Button, Typography, Avatar, Dropdown, theme, Drawer } from 'antd'
import {
  MessageOutlined,
  DatabaseOutlined,
  BarChartOutlined,
  FormOutlined,
  EyeOutlined,
  LogoutOutlined,
  UserOutlined,
  MenuFoldOutlined,
  MenuUnfoldOutlined,
  MenuOutlined,
  ApartmentOutlined,
} from '@ant-design/icons'
import { useAuthStore } from '../stores/authStore'

const { Sider, Content, Header } = Layout
const { Text } = Typography

export default function AppLayout() {
  const [collapsed, setCollapsed] = useState(false)
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const [isMobile, setIsMobile] = useState(window.innerWidth < 768)
  const navigate = useNavigate()
  const location = useLocation()
  const { username, userRole, logout } = useAuthStore()
  const { token } = theme.useToken()

  const isAdmin = userRole === 'admin'

  useEffect(() => {
    const handleResize = () => setIsMobile(window.innerWidth < 768)
    window.addEventListener('resize', handleResize)
    return () => window.removeEventListener('resize', handleResize)
  }, [])

  const menuItems = [
    { key: '/chat', icon: <MessageOutlined />, label: '对话' },
    { key: '/kb', icon: <DatabaseOutlined />, label: '知识库' },
    { key: '/feedback', icon: <FormOutlined />, label: isAdmin ? '反馈管理' : '我的反馈' },
    { key: '/evaluation', icon: <BarChartOutlined />, label: '评估' },
    ...(isAdmin
      ? [
          { key: '/vectors', icon: <EyeOutlined />, label: '向量监控' },
          { key: '/observability', icon: <ApartmentOutlined />, label: '可观测中心' },
        ]
      : []),
  ]

  // 定位当前菜单
  const selectedKey = menuItems.find((item) =>
    location.pathname.startsWith(item.key)
  )?.key || '/chat'

  useEffect(() => {
    // 首次进入默认跳转 /chat
    if (location.pathname === '/') navigate('/chat', { replace: true })
  }, [location.pathname, navigate])

  const userMenu = {
    items: [
      {
        key: 'logout',
        icon: <LogoutOutlined />,
        label: '退出登录',
        danger: true,
      },
    ],
    onClick: ({ key }: { key: string }) => {
      if (key === 'logout') {
        logout()
        navigate('/login')
      }
    },
  }

  const renderMenu = () => (
    <Menu
      mode="inline"
      selectedKeys={[selectedKey]}
      items={menuItems}
      onClick={({ key }) => {
        navigate(key)
        setMobileMenuOpen(false)
      }}
      style={{ borderRight: 0, marginTop: 4 }}
    />
  )

  return (
    <Layout style={{ minHeight: '100vh' }}>
      {/* 桌面端：固定侧边栏 */}
      {!isMobile && (
        <Sider
          collapsible
          collapsed={collapsed}
          onCollapse={setCollapsed}
          trigger={null}
          width={220}
          style={{
            background: token.colorBgContainer,
            borderRight: `1px solid ${token.colorBorderSecondary}`,
          }}
        >
          <div
            style={{
              height: 56,
              display: 'flex',
              alignItems: 'center',
              justifyContent: collapsed ? 'center' : 'flex-start',
              padding: collapsed ? 0 : '0 20px',
              borderBottom: `1px solid ${token.colorBorderSecondary}`,
            }}
          >
            {collapsed ? (
              <Text strong style={{ fontSize: 18 }}>R</Text>
            ) : (
              <Text strong style={{ fontSize: 16 }}>RAG 智能问答</Text>
            )}
          </div>
          {renderMenu()}
        </Sider>
      )}

      {/* 移动端：Drawer 侧滑菜单 */}
      {isMobile && (
        <Drawer
          placement="left"
          width={220}
          open={mobileMenuOpen}
          onClose={() => setMobileMenuOpen(false)}
          styles={{ body: { padding: 0 } }}
          title="RAG 智能问答"
        >
          {renderMenu()}
        </Drawer>
      )}

      <Layout>
        <Header
          style={{
            background: token.colorBgContainer,
            borderBottom: `1px solid ${token.colorBorderSecondary}`,
            padding: isMobile ? '0 12px' : '0 24px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            height: 56,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {isMobile ? (
              <Button
                type="text"
                icon={<MenuOutlined />}
                onClick={() => setMobileMenuOpen(true)}
              />
            ) : (
              <Button
                type="text"
                icon={collapsed ? <MenuUnfoldOutlined /> : <MenuFoldOutlined />}
                onClick={() => setCollapsed(!collapsed)}
              />
            )}
            {isMobile && (
              <Text strong style={{ fontSize: 15 }}>RAG 智能问答</Text>
            )}
          </div>

          <Dropdown menu={userMenu} placement="bottomRight">
            <div style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 8 }}>
              <Avatar size="small" icon={<UserOutlined />} />
              {!isMobile && <Text>{username}</Text>}
              {isAdmin && !isMobile && (
                <Text type="secondary" style={{ fontSize: 12 }}>管理员</Text>
              )}
            </div>
          </Dropdown>
        </Header>

        <Content style={{ overflow: 'auto', padding: isMobile ? 8 : 0 }}>
          <Outlet />
        </Content>
      </Layout>
    </Layout>
  )
}
