import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

type Stats = {
  min: number | null
  max: number | null
  mean: number | null
  std: number | null
  p5: number | null
  p95: number | null
}

type ValueRange = Stats & {
  group: string
  label: string
  unit: string
}

type HeadAngle = {
  label: string
  unit: string
  correlation: number | null
  sign_flipped: boolean
  mean_abs_diff: number | null
  mean_diff: number | null
}

type LandmarkError = {
  label: string
  openface_index: number
  mean_error_percent: number | null
  p95_error_percent: number | null
}

export type VideoResultData = {
  role: string
  video_name: string
  video_width?: number | null
  video_height?: number | null
  summary: {
    frame_count: number
    duration_sec: number | null
    success_rate: number | null
    failed_intervals: unknown[]
    confidence: Stats
    blink_count: number
    blinks_per_minute: number | null
    value_ranges: ValueRange[]
  }
  comparison: {
    success: {
      mediapipe_rate: number | null
      both_success: number
    }
    head_angles: HeadAngle[]
    landmarks: LandmarkError[]
  }
}

type BarItem = {
  label: string
  value: number
}

//一覧表に出すグループ
const TABLE_GROUPS = ['頭の角度・位置', '視線', 'アバター用']

function formatNumber(value: number | null, digits = 2) {
  return value === null ? '—' : value.toFixed(digits)
}

function formatPercent(value: number | null) {
  return value === null ? '—' : (value * 100).toFixed(1) + '%'
}

type StatTileProps = {
  label: string
  value: string
  note?: string
}

function StatTile({ label, value, note }: StatTileProps) {
  return (
    <div className="stat-tile">
      <p className="stat-label">{label}</p>
      <p className="stat-value">{value}</p>
      {note && <p className="stat-note">{note}</p>}
    </div>
  )
}

type MeanBarChartProps = {
  data: BarItem[]
  name: string
  labelWidth: number
  max?: number
}

//平均値の棒グラフ
function MeanBarChart({ data, name, labelWidth, max }: MeanBarChartProps) {
  return (
    <ResponsiveContainer width="100%" height={data.length * 26 + 40}>
      <BarChart
        data={data}
        layout="vertical"
        margin={{ top: 4, right: 24, bottom: 4, left: 8 }}
      >
        <CartesianGrid horizontal={false} stroke="var(--border)" />
        <XAxis
          type="number"
          domain={[0, max ?? 'auto']}
          tick={{ fill: 'var(--text)', fontSize: 12 }}
          stroke="var(--border)"
        />
        <YAxis
          type="category"
          dataKey="label"
          width={labelWidth}
          tick={{ fill: 'var(--text)', fontSize: 12 }}
          stroke="var(--border)"
          interval={0}
        />
        <Tooltip
          cursor={{ fill: 'var(--accent-bg)' }}
          contentStyle={{
            background: 'var(--bg)',
            border: '1px solid var(--border)',
            borderRadius: 6,
            fontSize: 13,
          }}
          labelStyle={{ color: 'var(--text-h)' }}
          itemStyle={{ color: 'var(--text-h)' }}
        />
        <Bar
          dataKey="value"
          name={name}
          fill="var(--accent)"
          barSize={12}
          radius={[0, 4, 4, 0]}
          isAnimationActive={false}
        />
      </BarChart>
    </ResponsiveContainer>
  )
}

type VideoResultProps = {
  result: VideoResultData
}

function VideoResult({ result }: VideoResultProps) {
  const { summary, comparison } = result

  const auData: BarItem[] = []
  for (const range of summary.value_ranges) {
    if (range.group === 'AU の強度' && range.mean !== null) {
      auData.push({ label: range.label, value: range.mean })
    }
  }

  const landmarkData: BarItem[] = []
  for (const landmark of comparison.landmarks) {
    if (landmark.mean_error_percent !== null) {
      landmarkData.push({
        label: landmark.label,
        value: landmark.mean_error_percent,
      })
    }
  }

  const tableRows = summary.value_ranges.filter((range) =>
    TABLE_GROUPS.includes(range.group),
  )

  return (
    <div className="video-result">
      <h3>{result.video_name} の結果</h3>

      <div className="stat-tiles">
        <StatTile
          label="動画の幅 x 高さ"
          value={
            result.video_width && result.video_height
              ? result.video_width + ' x ' + result.video_height
              : '—'
          }
          note="px"
        />
        <StatTile
          label="OpenFace 成功率"
          value={formatPercent(summary.success_rate)}
          note={summary.frame_count + ' コマ'}
        />
        <StatTile
          label="MediaPipe 成功率"
          value={formatPercent(comparison.success.mediapipe_rate)}
        />
        <StatTile
          label="失敗した区間"
          value={summary.failed_intervals.length + ' 件'}
        />
        <StatTile
          label="まばたき"
          value={summary.blink_count + ' 回'}
          note={'1分あたり ' + formatNumber(summary.blinks_per_minute, 1) + ' 回'}
        />
        <StatTile
          label="confidence の平均"
          value={formatNumber(summary.confidence.mean)}
        />
      </div>

      <h4>AU の平均強度(0～5)</h4>
      {auData.length > 0 ? (
        <MeanBarChart data={auData} name="平均強度" labelWidth={190} max={5} />
      ) : (
        <p className="empty">成功したコマがありません</p>
      )}

      <h4>OpenFace と MediaPipe の特徴点の平均ズレ(目の幅に対する %)</h4>
      {landmarkData.length > 0 ? (
        <MeanBarChart data={landmarkData} name="平均ズレ (%)" labelWidth={130} />
      ) : (
        <p className="empty">両方で成功したコマがありません</p>
      )}

      <h4>OpenFace と MediaPipe の頭の角度</h4>
      <table>
        <thead>
          <tr>
            <th>項目</th>
            <th>相関</th>
            <th>平均の差(度)</th>
            <th>符号</th>
          </tr>
        </thead>
        <tbody>
          {comparison.head_angles.map((angle) => (
            <tr key={angle.label}>
              <td>{angle.label}</td>
              <td>{formatNumber(angle.correlation)}</td>
              <td>{formatNumber(angle.mean_abs_diff)}</td>
              <td>{angle.sign_flipped ? '逆向き' : '同じ向き'}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <h4>平均値の一覧(OpenFace)</h4>
      <table>
        <thead>
          <tr>
            <th>項目</th>
            <th>平均</th>
            <th>範囲(5%～95%)</th>
            <th>単位</th>
          </tr>
        </thead>
        <tbody>
          {tableRows.map((range) => (
            <tr key={range.group + range.label}>
              <td>{range.label}</td>
              <td>{formatNumber(range.mean)}</td>
              <td>
                {formatNumber(range.p5)} ～ {formatNumber(range.p95)}
              </td>
              <td>{range.unit}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default VideoResult