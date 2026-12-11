import {
  Home,
  FolderKanban,
  Image as ImageIcon,
  BrainCircuit,
  Sparkles,
  HardDrive,
  Settings,
} from 'lucide-react';

export interface MainNavItem {
  href: string;
  label: string;
  shortLabel: string;
  sidebarLabel: string;
  icon: typeof Home;
  badge?: string;
  exact?: boolean;
}

export const MAIN_NAV_LINKS: MainNavItem[] = [
  { href: '/dashboard', label: 'Dashboard', shortLabel: 'Home', sidebarLabel: 'Dashboard', icon: Home, exact: true },
  { href: '/projects', label: 'Projects', shortLabel: 'Projects', sidebarLabel: 'Projects', icon: FolderKanban, exact: false },
  { href: '/figures', label: 'Figure Studio', shortLabel: 'Figures', sidebarLabel: 'Research Figure Studio', icon: ImageIcon, badge: 'FIG', exact: false },
  { href: '/automl', label: 'AutoML Studio', shortLabel: 'AutoML', sidebarLabel: 'AutoML Studio', icon: BrainCircuit, badge: 'ML', exact: false },
  { href: '/ai', label: 'AI Search', shortLabel: 'AI', sidebarLabel: 'AI Search', icon: Sparkles, exact: false },
  { href: '/storage', label: 'Local Storage', shortLabel: 'Storage', sidebarLabel: 'Local Storage', icon: HardDrive, exact: false },
  { href: '/settings', label: 'Settings', shortLabel: 'Settings', sidebarLabel: 'Settings', icon: Settings, exact: false },
];
