import { useState } from 'react'
import Icon from './Icons'

export default function Sidebar({ activeView, onNavigate }) {
  const [collapsed, setCollapsed] = useState(false)
  const [intelligenceOpen, setIntelligenceOpen] = useState(true)
  const [reportsOpen, setReportsOpen] = useState(true)
  const items = [
    ['dashboard', 'Overview', 'grid'],
    ['inspection', 'New inspection', 'scan'],
    ['history', 'Inspection history', 'history'],
    ['categories', 'Defect categories', 'scan'],
  ]
  return <aside className={`sidebar ${collapsed ? 'collapsed' : ''}`}>
    <div className="brand"><div className="brand-mark"><span></span><span></span><span></span></div><div><strong>INSPECTRA</strong><small>AI INSPECTION SYSTEM</small></div><button className="sidebar-toggle" onClick={() => setCollapsed(value => !value)} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}><Icon name="menu" size={17}/></button></div>
    <div className="sidebar-label">WORKSPACE</div>
    <nav>{items.map(([id, label, icon]) => <button key={id} className={activeView === id ? 'nav-item active' : 'nav-item'} onClick={() => onNavigate(id)}><Icon name={icon}/><span>{label}</span>{id === 'inspection' && <em>+</em>}</button>)}</nav>
    <div className="sidebar-group"><button className="sidebar-group-toggle" onClick={() => setIntelligenceOpen(value => !value)}><span>BUILDING INTELLIGENCE</span><b>{intelligenceOpen ? '−' : '+'}</b></button>{intelligenceOpen && <nav className="sidebar-subnav">{[['buildings','Buildings','grid'],['building-health','Building Health','check'],['floor-analytics','Floor Analytics','grid'],['defect-tracking','Defect Tracking','history'],['comparison','Before / After','scan'],['maintenance','Maintenance Planner','settings']].map(([id,label,icon]) => <button key={id} className={activeView === id ? 'nav-item active' : 'nav-item'} onClick={() => onNavigate(id)}><Icon name={icon}/><span>{label}</span></button>)}</nav>}</div>
    <div className="sidebar-group"><button className="sidebar-group-toggle" onClick={() => setReportsOpen(value => !value)}><span>REPORTS & ANALYTICS</span><b>{reportsOpen ? '−' : '+'}</b></button>{reportsOpen && <nav className="sidebar-subnav">{[['reports','Inspection Reports','history'],['analytics','Analytics Dashboard','grid'],['export','Export Data','arrow']].map(([id,label,icon]) => <button key={id} className={activeView === id ? 'nav-item active' : 'nav-item'} onClick={() => onNavigate(id)}><Icon name={icon}/><span>{label}</span></button>)}</nav>}</div>
    <div className="sidebar-bottom"><div className="sidebar-label">SYSTEM</div><button className={activeView === 'about' ? 'nav-item active' : 'nav-item'} onClick={() => onNavigate('about')}><Icon name="history"/><span>About INSPECTRA AI</span></button><button className={activeView === 'settings' ? 'nav-item active' : 'nav-item'} onClick={() => onNavigate('settings')}><Icon name="settings"/><span>Settings</span></button><div className="system-status"><span className="status-dot"></span><div><strong>AI engine online</strong><small>YOLO11 classification</small></div></div></div>
  </aside>
}
