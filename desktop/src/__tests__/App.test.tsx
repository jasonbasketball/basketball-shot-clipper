import { render, screen } from '@testing-library/react'
import { App } from '../App'


test('renders import heading', () => {
  render(<App />)
  expect(screen.getByText('篮球进球片段剪辑器')).toBeInTheDocument()
  expect(
    screen.getByText('导入篮球视频即可自动检测进球并剪出精彩片段，支持固定机位与手持动态机位。'),
  ).toBeInTheDocument()
  expect(screen.getByLabelText('源视频路径')).toBeInTheDocument()
  expect(screen.getByLabelText('输出目录')).toBeInTheDocument()
  expect(screen.getByLabelText('检测灵敏度')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: '选择视频' })).toBeInTheDocument()
  expect(screen.getByRole('button', { name: '选择输出文件夹' })).toBeInTheDocument()
  expect(screen.getByRole('button', { name: '开始剪辑' })).toBeInTheDocument()
})
