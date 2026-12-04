import { useEffect, useRef, useState } from 'react'

export function Countdown({ deadline, label, onElapsed, compact = false }: {
  deadline: number; label: string; onElapsed?: () => Promise<void>; compact?: boolean
}) {
  const [now, setNow] = useState(Date.now)
  const notified = useRef<number | null>(null)
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [])

  const seconds = Math.max(0, Math.ceil((deadline - now) / 1000))
  useEffect(() => {
    if (seconds === 0 && onElapsed && notified.current !== deadline) {
      notified.current = deadline
      void onElapsed().catch(() => {})
    }
  }, [deadline, onElapsed, seconds])

  const hours = Math.floor(seconds / 3600)
  const digits = [Math.floor(seconds / 60) % 60, seconds % 60]
  if (!compact || hours) digits.unshift(hours)
  const value = digits.map(digit => String(digit).padStart(2, '0')).join(':')
  return <span className="clock" role="timer" aria-label={label} aria-live="off">{value}</span>
}
