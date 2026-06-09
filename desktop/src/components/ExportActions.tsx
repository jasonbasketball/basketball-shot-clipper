type ExportActionsProps = {
  clusterId: string
  onExport: (clusterId: string) => void
}


export function ExportActions({ clusterId, onExport }: ExportActionsProps) {
  return (
    <button className="secondary-button" onClick={() => onExport(clusterId)}>
      导出分组
    </button>
  )
}
