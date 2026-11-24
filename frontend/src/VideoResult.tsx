import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import SeriesChart from './SeriesChart'
import type { SeriesRow } from './SeriesChart'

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
  raw_mean_error_percent?: number | null
  mean_dx_percent?: number | null
  mean_dy_percent?: number | null
  bias_dx_percent?: number | null
  bias_dy_percent?: number | null
}

type DirectionBucket = {
  label: string
  frame_count: number
  landmarks: {
    label: string
    mean_error_percent: number | null
    p95_error_percent: number | null
  }[]
}

type BlankReason = {
  reason: string
  frame_count: number
  rate: number | null
}

type BlankReasons = {
  blank_count: number
  blank_rate: number | null
  reasons: BlankReason[]
}

type AuRange = {
  label: string
  mean: number
  range: [number, number]
}

type AuChange = {
  code: string
  label: string
  active_percent: number | null
  range_percent: number | null
}

type LandmarkMeasure = 'error' | 'dx' | 'dy'
type LandmarkTableMode = 'after' | 'bias'
type LandmarkBarMode = 'after' | 'raw'
type DirectionAxis = 'yaw' | 'pitch'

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
    blank_reasons?: BlankReasons
    au_changes?: AuChange[]
    au_series?: SeriesRow[]
  }
  comparison: {
    success: {
      mediapipe_rate: number | null
      both_success: number
    }
    head_angles: HeadAngle[]
    landmarks: LandmarkError[]
    frontal_frame_count?: number
    landmark_by_direction?: Record<DirectionAxis, DirectionBucket[]>
    landmark_error_series?: SeriesRow[]
  }
}

type BarItem = {
  label: string
  value: number
  overlay?: number
}

//一覧表に出すグループ
const TABLE_GROUPS = ['頭の角度・位置', '視線', 'アバター用']
const DEFAULT_LINES = 4

//特徴点のズの種類
const LANDMARK_MEASURES: {
  key: LandmarkMeasure
  label: string
  suffix: string
}[] = [
  { key: 'error', label: 'ズレの大きさ', suffix: '' },
  { key: 'dx', label: '横のズレ', suffix: '_dx' },//右が+
  { key: 'dy', label: '縦のズレ', suffix: '_dy' },//下が+
]

//特徴点の日本語名
const LANDMARK_LABELS: Record<string, string> = {
  nose: '鼻先',
  chin: 'あご',
  eye_right_outer: '右目尻',
  eye_right_inner: '右目頭',
  eye_left_inner: '左目頭',
  eye_left_outer: '左目尻',
  mouth_right: '右口角',
  mouth_left: '左口角',
  lip_upper_outer: '上唇(外側)',
  lip_lower_outer: '下唇(外側)',
  lip_upper_inner: '上唇(内側)',
  lip_lower_inner: '下唇(内側)',
}

function landmarkLabel(name: string) {
  return LANDMARK_LABELS[name] ?? name
}

//顔の向き区分
const DIRECTION_AXES: { key: DirectionAxis; label: string }[] = [
  { key: 'yaw', label: 'ヨー(左右)' },
  { key: 'pitch', label: 'ピッチ(上下)' },
]

//空欄部位の日本語
const BLANK_PART_LABELS: Record<string, string> = {
  right_eye: '右目',
  left_eye: '左目',
  nose: '鼻',
  mouth: '口',
  chin: 'あご',
}

//空欄理由の日本語
function blankReasonLabel(reason: string) {
  if (reason === 'success_0') return '検出失敗'
  if (reason === 'low_confidence') return 'confidence 基準未満'
  if (reason === 'near_failure') return '失敗の前後'
  if (reason.startsWith('occluded:')) {
    const part = reason.slice('occluded:'.length)
    return '隠れ(' + (BLANK_PART_LABELS[part] ?? part) + ')'
  }
  return reason
}

//値の大きい順に示す
function topKeys<T>(
  items: T[],
  getKey: (item: T) => string,
  getValue: (item: T) => number | null | undefined,
) {
  return [...items]
    .sort((a, b) => (getValue(b) ?? -1) - (getValue(a) ?? -1))
    .slice(0, DEFAULT_LINES)
    .map(getKey)
}

//ズレの向きを示す
function formatDirection(
  value: number | null | undefined,
  plus: string,
  minus: string,
) {
  if (value === null || value === undefined) return '—'
  if (Math.abs(value) < 0.005) return '0.00'
  return (value > 0 ? plus : minus) + ' ' + Math.abs(value).toFixed(2)
}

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
  overlayName?: string
}

const BAR_SIZE = 12

//平均値の棒グラフ
function MeanBarChart({ data, name, labelWidth, max, overlayName }: MeanBarChartProps) {
  return (
    <ResponsiveContainer width="100%" height={data.length * 26 + 40}>
      <BarChart
        data={data}
        layout="vertical"
        margin={{ top: 4, right: 24, bottom: 4, left: 8 }}
        barGap={overlayName ? -BAR_SIZE : undefined}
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
          fillOpacity={overlayName ? 0.35 : 1}
          barSize={BAR_SIZE}
          radius={[0, 4, 4, 0]}
          isAnimationActive={false}
        />
        {overlayName && (
          <Bar
            dataKey="overlay"
            name={overlayName}
            fill="var(--accent)"
            barSize={BAR_SIZE}
            radius={[0, 4, 4, 0]}
            isAnimationActive={false}
          />
        )}
      </BarChart>
    </ResponsiveContainer>
  )
}

type AuRangeChartProps = {
  data: AuRange[]
}

type RangeShapeProps = {
  x: number
  y: number
  width: number
  height: number
  payload: AuRange
}

//範囲棒と平均の印
function RangeBarShape(props: unknown) {
  const { x, y, width, height, payload } = props as RangeShapeProps
  const [low, high] = payload.range
  const ratio = high > low ? (payload.mean - low) / (high - low) : 0
  const meanX = x + width * ratio
  const centerY = y + height / 2
  const size = 6

  return (
    <g>
      <rect
        x={x}
        y={y}
        width={Math.max(width, 2)}
        height={height}
        rx={3}
        fill="var(--series-1)"
        fillOpacity={0.45}
      />
      <path
        d={
          'M' + meanX + ',' + (centerY - size) +
          ' L' + (meanX + size) + ',' + centerY +
          ' L' + meanX + ',' + (centerY + size) +
          ' L' + (meanX - size) + ',' + centerY + ' Z'
        }
        fill="var(--series-2)"
        stroke="var(--bg)"
        strokeWidth={1}
      />
    </g>
  )
}

//AU範囲と平均のグラフ
function AuRangeChart({ data }: AuRangeChartProps) {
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
          domain={[0, 5]}
          tick={{ fill: 'var(--text)', fontSize: 12 }}
          stroke="var(--border)"
        />
        <YAxis
          type="category"
          dataKey="label"
          width={190}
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
          formatter={(_value, _name, item) => {
            const row = item.payload as AuRange
            return [
              row.range[0].toFixed(2) + ' ～ ' + row.range[1].toFixed(2) +
                ' / 平均 ' + row.mean.toFixed(2),
              '範囲',
            ]
          }}
        />
        <Bar
          dataKey="range"
          barSize={12}
          shape={RangeBarShape}
          isAnimationActive={false}
        />
      </BarChart>
    </ResponsiveContainer>
  )
}

type AuChangeChartProps = {
  data: AuChange[]
}

//AUの発生率と変動幅の棒グラフ
function AuChangeChart({ data }: AuChangeChartProps) {
  return (
    <ResponsiveContainer width="100%" height={data.length * 34 + 70}>
      <BarChart
        data={data}
        layout="vertical"
        barGap={2}
        margin={{ top: 4, right: 24, bottom: 4, left: 8 }}
      >
        <CartesianGrid horizontal={false} stroke="var(--border)" />
        <XAxis
          type="number"
          domain={[0, 100]}
          tickFormatter={(value) => value + '%'}
          tick={{ fill: 'var(--text)', fontSize: 12 }}
          stroke="var(--border)"
        />
        <YAxis
          type="category"
          dataKey="label"
          width={190}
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
          formatter={(value) => Number(value).toFixed(1) + '%'}
        />
        <Legend
          formatter={(value) => (
            <span style={{ color: 'var(--text)', fontSize: 13 }}>{value}</span>
          )}
        />
        <Bar
          dataKey="active_percent"
          name="発生率"
          fill="var(--series-1)"
          barSize={10}
          radius={[0, 4, 4, 0]}
          isAnimationActive={false}
        />
        <Bar
          dataKey="range_percent"
          name="変動幅"
          fill="var(--series-2)"
          barSize={10}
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
  const [landmarkMeasure, setLandmarkMeasure] = useState<LandmarkMeasure>('error')
  const [landmarkTableMode, setLandmarkTableMode] = useState<LandmarkTableMode>('after')
  const [landmarkBarMode, setLandmarkBarMode] = useState<LandmarkBarMode>('after')
  const [directionAxis, setDirectionAxis] = useState<DirectionAxis>('yaw')

  const blank = summary.blank_reasons
  const lowConfidence = blank?.reasons.find((item) => item.reason === 'low_confidence')
  const directionBuckets = comparison.landmark_by_direction?.[directionAxis] ?? []

  const auChanges = summary.au_changes ?? []
  const auSeries = summary.au_series ?? []
  const landmarkSeries = comparison.landmark_error_series ?? []
  const measure =
    LANDMARK_MEASURES.find((item) => item.key === landmarkMeasure) ??
    LANDMARK_MEASURES[0]

  const auRanges: AuRange[] = []
  for (const range of summary.value_ranges) {
    if (
      range.group === 'AU の強度' &&
      range.mean !== null &&
      range.p5 !== null &&
      range.p95 !== null
    ) {
      auRanges.push({ label: range.label, mean: range.mean, range: [range.p5, range.p95] })
    }
  }

  const landmarkData: BarItem[] = []
  for (const landmark of comparison.landmarks) {
    if (landmarkBarMode === 'after') {
      if (landmark.mean_error_percent !== null) {
        landmarkData.push({
          label: landmarkLabel(landmark.label),
          value: landmark.mean_error_percent,
        })
      }
    } else if (
      landmark.raw_mean_error_percent !== null &&
      landmark.raw_mean_error_percent !== undefined
    ) {
      //一定ズレの大きさ
      const bias = Math.hypot(landmark.bias_dx_percent ?? 0, landmark.bias_dy_percent ?? 0)
      landmarkData.push({
        label: landmarkLabel(landmark.label),
        value: landmark.raw_mean_error_percent,
        overlay: bias,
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
        <StatTile
          label="confidence 基準未満"
          value={blank ? formatPercent(lowConfidence?.rate ?? 0) : '—'}
          note={blank ? (lowConfidence?.frame_count ?? 0) + ' コマ' : undefined}
        />
        <div className="stat-tile">
          <p className="stat-label">空欄にしたコマ</p>
          <p className="stat-value">{blank ? formatPercent(blank.blank_rate) : '—'}</p>
          {blank && <p className="stat-note">{blank.blank_count} コマ</p>}
          {blank && blank.reasons.length > 0 && (
            <ul className="stat-breakdown">
              {blank.reasons.map((item) => (
                <li key={item.reason}>
                  <span>{blankReasonLabel(item.reason)}</span>
                  <span>{formatPercent(item.rate)}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <h4>AUの強度範囲と平均</h4>
      <p className="note">棒: 5%～95% の範囲 / ◆: 平均</p>
      {auRanges.length > 0 ? (
        <AuRangeChart data={auRanges} />
      ) : (
        <p className="empty">成功したコマがありません</p>
      )}

      <h4>AU の時系列(強度 0～5)</h4>
      {auSeries.length > 0 ? (
        <SeriesChart
          rows={auSeries}
          options={auChanges.map((au) => ({ key: au.code, label: au.label }))}
          defaultKeys={topKeys(
            auChanges,
            (au) => au.code,
            (au) => au.range_percent,
          )}
          unit=""
          domain={[0, 5]}
        />
      ) : (
        <p className="empty">時系列のデータがありません</p>
      )}

      <h4>動画全体での AU値 の変化(%)</h4>
      <p className="note">
        発生率: AUが出ていたコマ割合 / 変動幅: AU強度の使った幅
      </p>
      {auChanges.length > 0 ? (
        <AuChangeChart data={auChanges} />
      ) : (
        <p className="empty">AU の変化のデータがありません</p>
      )}

      <h4>OpenFace と MediaPipe の特徴点の平均ズレ(目幅 %)</h4>
      <div className="measure-options">
        <label>
          <input
            type="radio"
            name="landmark-bar-mode"
            checked={landmarkBarMode === 'after'}
            onChange={() => setLandmarkBarMode('after')}
          />
          一定ズレを引いた後
        </label>
        <label>
          <input
            type="radio"
            name="landmark-bar-mode"
            checked={landmarkBarMode === 'raw'}
            onChange={() => setLandmarkBarMode('raw')}
          />
          一定ズレを引く前
        </label>
      </div>
      {landmarkBarMode === 'raw' && (
        <p className="note">薄い棒: 平均ズレ / 濃い帯: 一定ズレの大きさ</p>
      )}
      {landmarkData.length > 0 ? (
        <MeanBarChart
          data={landmarkData}
          name={landmarkBarMode === 'after' ? '平均ズレ (%)' : '引く前の平均ズレ (%)'}
          labelWidth={100}
          overlayName={landmarkBarMode === 'raw' ? '一定ズレ (%)' : undefined}
        />
      ) : landmarkBarMode === 'raw' && comparison.landmarks.length > 0 ? (
        <p className="empty">引く前の値がありません(結果を作り直して)</p>
      ) : (
        <p className="empty">両方で成功したコマがありません</p>
      )}

      <h4>特徴点のズレの向き(目の幅に対する %)</h4>
      <p className="note">
        MediaPipe から見た OpenFace の位置  (左右・上下は画像上の向き)
      </p>
      <div className="measure-options">
        <label>
          <input
            type="radio"
            name="landmark-table-mode"
            checked={landmarkTableMode === 'after'}
            onChange={() => setLandmarkTableMode('after')}
          />
          一定ズレを引いた後
        </label>
        <label>
          <input
            type="radio"
            name="landmark-table-mode"
            checked={landmarkTableMode === 'bias'}
            onChange={() => setLandmarkTableMode('bias')}
          />
          引いた一定ズレ
        </label>
      </div>
      {landmarkTableMode === 'bias' && (
        <p className="note">
          正面に近いコマ {comparison.frontal_frame_count ?? '—'} コマでのズレの中央値
        </p>
      )}
      <table>
        <thead>
          {landmarkTableMode === 'after' ? (
            <tr>
              <th>特徴点</th>
              <th>平均ズレ</th>
              <th>95%値</th>
              <th>横の平均</th>
              <th>縦の平均</th>
            </tr>
          ) : (
            <tr>
              <th>特徴点</th>
              <th>一定ズレ(横)</th>
              <th>一定ズレ(縦)</th>
            </tr>
          )}
        </thead>
        <tbody>
          {comparison.landmarks.map((landmark) =>
            landmarkTableMode === 'after' ? (
              <tr key={landmark.label}>
                <td>{landmarkLabel(landmark.label)}</td>
                <td>{formatNumber(landmark.mean_error_percent)}</td>
                <td>{formatNumber(landmark.p95_error_percent)}</td>
                <td>{formatDirection(landmark.mean_dx_percent, '右へ', '左へ')}</td>
                <td>{formatDirection(landmark.mean_dy_percent, '下へ', '上へ')}</td>
              </tr>
            ) : (
              <tr key={landmark.label}>
                <td>{landmarkLabel(landmark.label)}</td>
                <td>{formatDirection(landmark.bias_dx_percent, '右へ', '左へ')}</td>
                <td>{formatDirection(landmark.bias_dy_percent, '下へ', '上へ')}</td>
              </tr>
            ),
          )}
        </tbody>
      </table>

      <h4>顔の向きの区分ごとのズレ -一定ズレ</h4>
      {directionBuckets.length > 0 ? (
        <>
          <div className="measure-options">
            {DIRECTION_AXES.map((axis) => (
              <label key={axis.key}>
                <input
                  type="radio"
                  name="direction-axis"
                  checked={directionAxis === axis.key}
                  onChange={() => setDirectionAxis(axis.key)}
                />
                {axis.label}
              </label>
            ))}
          </div>
          <p className="note">平均ズレ / コマが足りない区分は「コマ不足」</p>
          <table>
            <thead>
              <tr>
                <th>特徴点</th>
                {directionBuckets.map((bucket) => (
                  <th key={bucket.label}>
                    {bucket.label} ({bucket.frame_count} コマ)
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {comparison.landmarks.map((landmark) => (
                <tr key={landmark.label}>
                  <td>{landmarkLabel(landmark.label)}</td>
                  {directionBuckets.map((bucket) => {
                    const item = bucket.landmarks.find((row) => row.label === landmark.label)
                    return (
                      <td key={bucket.label}>
                        {item && item.mean_error_percent !== null
                          ? formatNumber(item.mean_error_percent) +
                            ' (' + formatNumber(item.p95_error_percent) + ')'
                          : 'コマ不足'}
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </>
      ) : (
        <p className="empty">顔の向きの区分のデータがありません</p>
      )}

      <h4>特徴点のズレの時系列(目の幅に対する %)</h4>
      {landmarkSeries.length > 0 ? (
        <>
          <div className="measure-options">
            {LANDMARK_MEASURES.map((item) => (
              <label key={item.key}>
                <input
                  type="radio"
                  name="landmark-measure"
                  checked={landmarkMeasure === item.key}
                  onChange={() => setLandmarkMeasure(item.key)}
                />
                {item.label}
              </label>
            ))}
          </div>
          <SeriesChart
            rows={landmarkSeries}
            options={comparison.landmarks.map((landmark) => ({
              key: landmark.label,
              label: landmarkLabel(landmark.label),
            }))}
            defaultKeys={topKeys(
              comparison.landmarks,
              (landmark) => landmark.label,
              (landmark) => landmark.mean_error_percent,
            )}
            unit="%"
            keySuffix={measure.suffix}
            zeroLine={landmarkMeasure !== 'error'}
          />
        </>
      ) : (
        <p className="empty">時系列のデータがありません</p>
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
            <th>範囲</th>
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