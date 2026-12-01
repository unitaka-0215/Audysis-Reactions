import { DEVICE_LABELS, STATUS_LABELS, formatSeconds } from './sessionState'
import type { Device, QueueGroup } from './sessionState'

type StageQueueProps = {
  device: Device
  group: QueueGroup
  now: number
}

//処理中と次の二つの工程
function StageQueue({ device, group, now }: StageQueueProps) {
  return (
    <div className="stage-queue">
      <h4>{DEVICE_LABELS[device]}</h4>
      {group.items.length === 0 ? (
        <p className="note">待っている工程はありません</p>
      ) : (
        <>
          <p className="current-video">
            {group.videoName ? '処理中の動画' : '次に処理する工程'}
            {group.videoName && <span className="file-name">{group.videoName}</span>}
          </p>
          <ol>
            {group.items.map((item) => (
              <li key={item.key} className={item.status === 'processing' ? 'current' : 'next'}>
                <span className={'dot ' + item.status} title={STATUS_LABELS[item.status]} aria-label={STATUS_LABELS[item.status]} />
                {item.label}
                {item.status === 'processing' && item.startedAt && (
                  <span className="elapsed">
                    {item.clips && item.clips + ' · '}
                    {formatSeconds((now - Date.parse(item.startedAt)) / 1000)}
                    {item.estimatedSec !== null && ' / 見込み ' + formatSeconds(item.estimatedSec)}
                  </span>
                )}
              </li>
            ))}
          </ol>
        </>
      )}
    </div>
  )
}

export default StageQueue
