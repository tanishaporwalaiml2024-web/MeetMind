import type { Metadata } from 'next';
import './globals.css';
export const metadata: Metadata = { title: 'MeetMind — Meeting Intelligence', description: 'Turn conversations into clear outcomes.' };
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
