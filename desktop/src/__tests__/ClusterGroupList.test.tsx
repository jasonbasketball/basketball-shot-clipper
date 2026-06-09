import { fireEvent, render, screen } from '@testing-library/react'
import { ClusterGroupList } from '../components/ClusterGroupList'


test('renders grouped clips and renames a cluster', () => {
  const onRename = vi.fn()

  render(
    <ClusterGroupList
      clusters={[
        { clusterId: 'person_01', displayName: 'Person A', clipIds: ['clip-1'] },
      ]}
      clips={[
        { clipId: 'clip-1', clipPath: 'clips/shot_001.mp4', clusterId: 'person_01', shotIndex: 1, timestampSeconds: 12.5 },
      ]}
      onRename={onRename}
    />,
  )

  fireEvent.change(screen.getByLabelText('重命名 Person A'), { target: { value: '张三' } })
  fireEvent.click(screen.getByText('保存名称'))

  expect(screen.getByText('shot_001.mp4')).toBeInTheDocument()
  expect(onRename).toHaveBeenCalledWith('person_01', '张三')
})
