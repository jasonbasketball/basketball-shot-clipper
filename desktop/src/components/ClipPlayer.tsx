type ClipPlayerProps = {
  clipPath: string
}


export function ClipPlayer({ clipPath }: ClipPlayerProps) {
  const fileName = clipPath.split('/').pop() || clipPath

  return (
    <div className="clip-card">
      <p className="clip-label">预览</p>
      <p className="clip-name">{fileName}</p>
      <p className="clip-path">{clipPath}</p>
    </div>
  )
}
