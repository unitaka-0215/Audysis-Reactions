import { useState } from 'react'
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts'

export type SeriesRow = Record<string, number | null>

export type SeriesOption = {
  key: string
  label: string
}

//時系列AUの表示数
const MAX_LINES = 8

type TooltipItem = {
  name?: string | number
  value?: unknown
  color?: string
  dataKey?: unknown
}

type SeriesTooltipProps = {
  active?: boolean
  label?: unknown
  payload?: readonly TooltipItem[]
  unit: string
}

function SeriesTooltip({ active, label, payload, unit }: SeriesTooltipProps) {
  if (!active || !payload || payload.length === 0) return null

  //空欄にしたコマの線が点線
  const items = payload.filter((item) => {
    if (item.value === null || item.value === undefined) return false
    const key = String(item.dataKey)
    if (!key.endsWith('_blank')) return true
    const solid = payload.find((other) => String(other.dataKey) === key.slice(0, -'_blank'.length))
    return solid?.value === null || solid?.value === undefined
  })
  if (items.length === 0) return null

  return (
    <div className="series-tooltip">
      <p>{Number(label).toFixed(2)} 秒</p>
      {items.map((item) => (
        <p key={String(item.dataKey)}>
          <span className="swatch" style={{ background: item.color }} />
          {item.name}: {Number(item.value).toFixed(2)}
          {unit}
        </p>
      ))}
    </div>
  )
}


type SeriesChartProps = {
  rows: SeriesRow[]
  options: SeriesOption[]
  defaultKeys: string[]
  unit: string
  keySuffix?: string
  domain?: [number, number]
  zeroLine?: boolean
}


//各項目の時系列グラフ
function SeriesChart({
  rows,
  options,
  defaultKeys,
  unit,
  keySuffix = '',
  domain,
  zeroLine = false,
}: SeriesChartProps) {
  
  const [slots, setSlots] = useState<(string | null)[]>(() =>
    Array.from({ length: MAX_LINES }, (_, index) => defaultKeys[index] ?? null),
  )

  const count = slots.filter((key) => key !== null).length
  const full = count === MAX_LINES

  function toggle(key: string) {
    setSlots((current) => {
      const next = [...current]
      const index = next.indexOf(key)
      if (index >= 0) {
        next[index] = null
      } else {
        const free = next.indexOf(null)
        if (free < 0) return current
        next[free] = key
      }
      return next
    })
  }

  function clear() {
    setSlots(Array.from({ length: MAX_LINES }, () => null))
  }

  return (
    <div className="series-chart">
      <div className="series-picker">
        <div className="series-picker-head">
          <span>
            表示する項目 {count} / {MAX_LINES}
          </span>
          <button
            type="button"
            className="series-clear"
            disabled={count === 0}
            onClick={clear}
          >
            すべて外す
          </button>
        </div>
        <div className="series-options">
          {options.map((option) => {
            const slot = slots.indexOf(option.key)
            const disabled = slot < 0 && full
            return (
              <label
                key={option.key}
                className={'series-option' + (disabled ? ' disabled' : '')}
                title={option.label}
              >
                <input
                  type="checkbox"
                  checked={slot >= 0}
                  disabled={disabled}
                  onChange={() => toggle(option.key)}
                />
                <span
                  className="swatch"
                  style={{
                    background: slot >= 0 ? `var(--series-${slot + 1})` : 'transparent',
                  }}
                />
                <span className="series-option-label">{option.label}</span>
              </label>
            )
          })}
        </div>
      </div>
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={rows} margin={{ top: 8, right: 24, bottom: 4, left: 8 }}>
          <CartesianGrid vertical={false} stroke="var(--border)" />
          <XAxis
            type="number"
            dataKey="time"
            domain={['dataMin', 'dataMax']}
            tickFormatter={(value) => Number(value).toFixed(0) + '秒'}
            tick={{ fill: 'var(--text)', fontSize: 12 }}
            stroke="var(--border)"
          />
          <YAxis
            domain={domain ?? ['auto', 'auto']}
            width={44}
            tick={{ fill: 'var(--text)', fontSize: 12 }}
            stroke="var(--border)"
          />
          {zeroLine && <ReferenceLine y={0} stroke="var(--text)" />}
          <Tooltip content={<SeriesTooltip unit={unit} />} />
          {slots.map((key, index) => {
            const option = options.find((item) => item.key === key)
            if (!option) return null
            const dataKey = option.key + keySuffix
            const color = `var(--series-${index + 1})`
            return [
              //空欄にしたコマ(点線・実線の下)
              <Line
                key={option.key + '_blank'}
                type="linear"
                dataKey={dataKey + '_blank'}
                name={option.label + '(空欄)'}
                stroke={color}
                strokeWidth={2}
                strokeDasharray="4 3"
                dot={false}
                isAnimationActive={false}
              />,
              <Line
                key={option.key}
                type="linear"
                dataKey={dataKey}
                name={option.label}
                stroke={color}
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />,
            ]
          })}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export default SeriesChart