import { fireEvent, render, screen } from '@testing-library/react'
import { ClusterGroupList } from '../components/ClusterGroupList'

test('keeps unverified score changes out of the selection until reviewed', async () => {
  const onSave = vi.fn().mockResolvedValue('D:/clips/精选_001.mp4')
  const clips = ['score_rim', 'score_review', 'ball_descend(n=7)'].map((ballEvidence, i) => ({
    clipId: `clip-${i+1}`, clipPath: `clip-${i+1}.mp4`, shotIndex: i+1,
    clusterId: 'unknown', timestampSeconds: i*10, ballEvidence,
  }))
  render(<ClusterGroupList
    clusters={[{ clusterId: 'unknown', displayName: '未分组', clipIds: clips.map(c => c.clipId) }]}
    clips={clips} onRename={vi.fn()} onSave={onSave} />)
  expect(screen.getByLabelText('选中片段 2')).not.toBeChecked()
  expect(screen.getByText('已选 2 / 3 段')).toBeInTheDocument()
  fireEvent.click(screen.getByLabelText('选中片段 1'))
  fireEvent.click(screen.getByText('另存精选集'))
  expect(onSave).toHaveBeenCalledWith(['clip-3'])
  expect(await screen.findByText('播放精选集')).toBeInTheDocument()
  fireEvent.click(screen.getByText('全选'))
  fireEvent.click(screen.getByText('清空选择'))
  expect(screen.getByText('另存精选集')).toBeDisabled()
})
