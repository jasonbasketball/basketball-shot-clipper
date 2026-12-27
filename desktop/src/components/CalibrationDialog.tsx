import { useEffect, useRef, useState } from 'react'


type RoiBox = { x1: number; y1: number; x2: number; y2: number }

type DragMode = 'idle' | 'move' | 'resize-nw' | 'resize-ne' | 'resize-sw' | 'resize-se' | 'recenter'

type Props = {
  previewImage: string
  autoSuggestion: number[] | null
  warning: string | null
  onConfirm: (roi: RoiBox) => void
  onCancel: () => void
}


const PRESET_SIZES: Array<{ label: string; w: number; h: number }> = [
  { label: '小 (24×32)', w: 24, h: 32 },
  { label: '中 (42×42)', w: 42, h: 42 },
  { label: '大 (96×80)', w: 96, h: 80 }
]


export function CalibrationDialog({ previewImage, autoSuggestion, warning, onConfirm, onCancel }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const [imgSize, setImgSize] = useState<{ w: number; h: number } | null>(null)
  const [, resized] = useState(0)
  const [box, setBox] = useState<{ cx: number; cy: number; w: number; h: number } | null>(null)
  const [preset, setPreset] = useState<number>(1)
  const dragRef = useRef<{ mode: DragMode; startBox: NonNullable<typeof box>; startMouse: { x: number; y: number } } | null>(null)

  useEffect(() => {
    const img = new Image()
    img.onload = () => setImgSize({ w: img.naturalWidth, h: img.naturalHeight })
    img.src = previewImage
    const observer = new ResizeObserver(() => resized(n => n + 1))
    if (containerRef.current) observer.observe(containerRef.current)
    return () => observer.disconnect()
  }, [previewImage])

  useEffect(() => {
    if (!imgSize) return
    if (box !== null) return
    // 第一次打开: 优先用 autoSuggestion (若有), 否则用预设居中
    const sz = PRESET_SIZES[preset]
    if (autoSuggestion && autoSuggestion.length === 4) {
      const cx = (autoSuggestion[0] + autoSuggestion[2]) / 2
      const cy = (autoSuggestion[1] + autoSuggestion[3]) / 2
      setBox({ cx, cy, w: autoSuggestion[2] - autoSuggestion[0], h: autoSuggestion[3] - autoSuggestion[1] })
      setPreset(1)
    } else {
      setBox({ cx: imgSize.w / 2, cy: imgSize.h / 2, w: sz.w, h: sz.h })
    }
  }, [imgSize, autoSuggestion, preset, box])

  const getImageCoords = (event: React.MouseEvent | MouseEvent): { x: number; y: number } | null => {
    const el = containerRef.current
    if (!el || !imgSize) return null
    const rect = el.getBoundingClientRect()
    const scaleX = imgSize.w / rect.width
    const scaleY = imgSize.h / rect.height
    const cx = (event.clientX - rect.left) * scaleX
    const cy = (event.clientY - rect.top) * scaleY
    return { x: cx, y: cy }
  }

  const inBox = (px: number, py: number, b: { cx: number; cy: number; w: number; h: number }): boolean => {
    const x1 = b.cx - b.w / 2
    const y1 = b.cy - b.h / 2
    const x2 = b.cx + b.w / 2
    const y2 = b.cy + b.h / 2
    return px >= x1 && px <= x2 && py >= y1 && py <= y2
  }

  const hitHandle = (px: number, py: number, b: { cx: number; cy: number; w: number; h: number }): DragMode => {
    const H = Math.min(12, b.w * .38, b.h * .38)
    const corners = [
      { mode: 'resize-nw' as DragMode, x: b.cx - b.w / 2, y: b.cy - b.h / 2 },
      { mode: 'resize-ne' as DragMode, x: b.cx + b.w / 2, y: b.cy - b.h / 2 },
      { mode: 'resize-sw' as DragMode, x: b.cx - b.w / 2, y: b.cy + b.h / 2 },
      { mode: 'resize-se' as DragMode, x: b.cx + b.w / 2, y: b.cy + b.h / 2 }
    ]
    for (const c of corners) {
      if (Math.hypot(px - c.x, py - c.y) <= H) return c.mode
    }
    return 'idle'
  }

  const handleMouseDown = (event: React.MouseEvent) => {
    if (!imgSize || !box) return
    const pt = getImageCoords(event)
    if (!pt) return
    const handle = hitHandle(pt.x, pt.y, box)
    if (handle !== 'idle') {
      dragRef.current = { mode: handle, startBox: { ...box }, startMouse: pt }
      event.preventDefault()
      return
    }
    if (inBox(pt.x, pt.y, box)) {
      dragRef.current = { mode: 'move', startBox: { ...box }, startMouse: pt }
      event.preventDefault()
      return
    }
    // 点击框外: 把框中心挪到点击位置 (新位置 = 自动)
    setBox({ ...box, cx: clamp(pt.x, box.w / 2, imgSize.w - box.w / 2), cy: clamp(pt.y, box.h / 2, imgSize.h - box.h / 2) })
    dragRef.current = { mode: 'recenter', startBox: { ...box }, startMouse: pt }
    event.preventDefault()
  }

  const handleMouseMove = (event: React.MouseEvent) => {
    if (!dragRef.current || !box || !imgSize) return
    const drag = dragRef.current
    const pt = getImageCoords(event)
    if (!pt) return
    const dx = pt.x - drag.startMouse.x
    const dy = pt.y - drag.startMouse.y

    if (drag.mode === 'move') {
      const newCx = clamp(drag.startBox.cx + dx, drag.startBox.w / 2, imgSize.w - drag.startBox.w / 2)
      const newCy = clamp(drag.startBox.cy + dy, drag.startBox.h / 2, imgSize.h - drag.startBox.h / 2)
      setBox({ ...box, cx: newCx, cy: newCy })
      return
    }
    if (drag.mode === 'recenter') {
      setBox({ ...box, cx: clamp(pt.x, box.w / 2, imgSize.w - box.w / 2), cy: clamp(pt.y, box.h / 2, imgSize.h - box.h / 2) })
      return
    }
    if (drag.mode.startsWith('resize-')) {
      const start = drag.startBox
      const west = drag.mode.endsWith('w')
      const north = drag.mode.includes('-n')
      const anchorX = start.cx + (west ? 1 : -1) * start.w / 2
      const anchorY = start.cy + (north ? 1 : -1) * start.h / 2
      const x = west ? clamp(pt.x, 0, anchorX - 10) : clamp(pt.x, anchorX + 10, imgSize.w)
      const y = north ? clamp(pt.y, 0, anchorY - 10) : clamp(pt.y, anchorY + 10, imgSize.h)
      setBox({ cx: (x + anchorX) / 2, cy: (y + anchorY) / 2, w: Math.abs(x-anchorX), h: Math.abs(y-anchorY) })
    }
  }

  const handleMouseUp = () => {
    dragRef.current = null
  }

  const recenter = () => {
    if (!imgSize) return
    const sz = PRESET_SIZES[preset]
    setBox({ cx: imgSize.w / 2, cy: imgSize.h / 2, w: sz.w, h: sz.h })
  }

  const applyPreset = (i: number) => {
    setPreset(i)
    if (!imgSize || !box) return
    const sz = PRESET_SIZES[i]
    const w = Math.min(sz.w, imgSize.w)
    const h = Math.min(sz.h, imgSize.h)
    setBox({ cx: clamp(box.cx, w/2, imgSize.w-w/2), cy: clamp(box.cy, h/2, imgSize.h-h/2), w, h })
  }

  const handleConfirm = () => {
    if (!box) return
    const x1 = Math.round(box.cx - box.w / 2)
    const y1 = Math.round(box.cy - box.h / 2)
    const x2 = Math.round(box.cx + box.w / 2)
    const y2 = Math.round(box.cy + box.h / 2)
    onConfirm({ x1, y1, x2, y2 })
  }

  const renderBox = (): { left: number; top: number; width: number; height: number } | null => {
    if (!box || !imgSize || !containerRef.current) return null
    const rect = containerRef.current.getBoundingClientRect()
    const scaleX = rect.width / imgSize.w
    const scaleY = rect.height / imgSize.h
    return {
      left: (box.cx - box.w / 2) * scaleX,
      top: (box.cy - box.h / 2) * scaleY,
      width: box.w * scaleX,
      height: box.h * scaleY
    }
  }

  const renderHandles = (b: ReturnType<typeof renderBox>) => {
    if (!b) return null
    const s = 14
    const s2 = s / 2
    const pos = [
      { key: 'nw', left: b.left - s2, top: b.top - s2, cursor: 'nwse-resize' },
      { key: 'ne', left: b.left + b.width - s2, top: b.top - s2, cursor: 'nesw-resize' },
      { key: 'sw', left: b.left - s2, top: b.top + b.height - s2, cursor: 'nesw-resize' },
      { key: 'se', left: b.left + b.width - s2, top: b.top + b.height - s2, cursor: 'nwse-resize' }
    ]
    return pos.map((p) => (
      <div
        key={p.key}
        className="calib-handle"
        style={{ left: p.left, top: p.top, width: s, height: s, cursor: p.cursor }}
      />
    ))
  }

  const b = renderBox()
  const roiToShow = box
    ? { x1: Math.round(box.cx - box.w / 2), y1: Math.round(box.cy - box.h / 2), x2: Math.round(box.cx + box.w / 2), y2: Math.round(box.cy + box.h / 2) }
    : null

  return (
    <div className="calib-overlay" role="dialog" aria-modal="true">
      <div className="calib-card">
        <header className="calib-header">
          <h2>标定最近篮筐</h2>
          {warning ? (
            <div className="calib-warning">{warning}</div>
          ) : (
            <p>请紧贴近筐的篮网框选。点击篮网中心可移动选框，拖动四角可调整大小。</p>
          )}
          {imgSize ? (
            <p className="calib-hint">图像尺寸 {imgSize.w}×{imgSize.h}，框中心 ({Math.round(box?.cx ?? 0)}, {Math.round(box?.cy ?? 0)}), 框尺寸 {Math.round(box?.w ?? 0)}×{Math.round(box?.h ?? 0)}</p>
          ) : null}
          <div className="calib-tools">
            <span className="calib-tools-label">框大小</span>
            {PRESET_SIZES.map((p, i) => (
              <button
                key={p.label}
                type="button"
                className={`btn btn-ghost btn-sm${i === preset ? ' is-active' : ''}`}
                onClick={() => applyPreset(i)}
              >
                {p.label}
              </button>
            ))}
            <button type="button" className="btn btn-ghost btn-sm" onClick={recenter} title="把框放回画面中央">
              居中
            </button>
          </div>
        </header>
        <div
          ref={containerRef}
          className="calib-image-area"
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
        >
          <img
            src={previewImage}
            alt="video-preview"
            draggable={false}
          />
          {b && roiToShow ? (
            <div
              className="calib-box"
              style={{ left: b.left, top: b.top, width: b.width, height: b.height, cursor: 'move' }}
            >
              <span className="calib-box-coords">
                {roiToShow.x1},{roiToShow.y1} – {roiToShow.x2},{roiToShow.y2}
              </span>
            </div>
          ) : null}
          {renderHandles(b)}
        </div>
        <footer className="calib-footer">
          <span className="calib-status">
            {roiToShow
              ? `当前范围 (${roiToShow.x1}, ${roiToShow.y1}) – (${roiToShow.x2}, ${roiToShow.y2})  尺寸 ${roiToShow.x2 - roiToShow.x1}×${roiToShow.y2 - roiToShow.y1}`
              : '请选择框尺寸'}
          </span>
          <div className="calib-actions">
            <button type="button" className="btn btn-ghost" onClick={onCancel}>
              取消
            </button>
            <button type="button" className="btn btn-primary" onClick={handleConfirm} disabled={!box}>
              确认并开始剪辑
            </button>
          </div>
        </footer>
      </div>
    </div>
  )
}


function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v))
}
