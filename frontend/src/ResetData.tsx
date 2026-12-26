import { useState } from 'react'
import { errorDetail } from './api'

//登録セッションと出力の削除
function ResetData() {
  const [resetting, setResetting] = useState(false)
  const [message, setMessage] = useState('')

  async function reset() {
    if (!window.confirm('処理中のものを止めて、登録したセッションと出力をすべて消します。元に戻せません。よろしいですか？')) return

    setResetting(true)
    setMessage('')
    try {
      const response = await fetch('/api/reset', { method: 'POST' })
      if (!response.ok) {
        setMessage(await errorDetail(response, 'リセットできませんでした'))
        return
      }
      window.location.reload()
    } catch {
      setMessage('リセットできませんでした')
    } finally {
      setResetting(false)
    }
  }

  return (
    <section id="reset">
      <h2>リセット</h2>
      <button type="button" className="reset-button" disabled={resetting} onClick={reset}>
        {resetting ? 'リセット中…' : '登録をすべて消す'}
      </button>
      {message && <p className="status error">{message}</p>}
    </section>
  )
}

export default ResetData
