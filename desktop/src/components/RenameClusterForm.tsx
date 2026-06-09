import { useState } from 'react'


type RenameClusterFormProps = {
  clusterId: string
  displayName: string
  onRename: (clusterId: string, displayName: string) => void
}


export function RenameClusterForm({ clusterId, displayName, onRename }: RenameClusterFormProps) {
  const [value, setValue] = useState(displayName)

  return (
    <div className="rename-form">
      <label>
        重命名 {displayName}
        <input
          aria-label={`重命名 ${displayName}`}
          className="text-input"
          value={value}
          onChange={(event) => setValue(event.target.value)}
        />
      </label>
      <button className="secondary-button" onClick={() => onRename(clusterId, value)}>
        保存名称
      </button>
    </div>
  )
}
