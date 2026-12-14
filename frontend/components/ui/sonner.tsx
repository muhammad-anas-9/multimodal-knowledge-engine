'use client'

import { Toaster as Sonner, type ToasterProps } from 'sonner'

// The app is always dark, so no theme provider is needed.
const Toaster = (props: ToasterProps) => (
  <Sonner
    theme="dark"
    className="toaster group"
    style={
      {
        '--normal-bg': 'var(--popover)',
        '--normal-text': 'var(--popover-foreground)',
        '--normal-border': 'var(--border)',
      } as React.CSSProperties
    }
    {...props}
  />
)

export { Toaster }
