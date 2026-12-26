# AI学習用データセット

「処理結果全体の確認」で「学習用ZIPを作成」を押すと、サーバーを実行しているユーザーの
`~/Audysis-Output/Datasets/training-日時.zip` に保存します。API は `POST /api/datasets` です。
全体確認を終えた話し手・聞き手のペアをまとめます。処理中、保留、エラー、除外のセッションは対象外です。
毎回新しいファイルを作成します。レビューを修正した場合は再作成してください。
ZIPには本人を識別できる映像・音声・発話内容が含まれます。セッションをリセットしても出力済みZIPは残ります。

## 話し手の連続文字起こし

文字起こし工程のバージョン3では、話し手のWAV全体を一度にWhisperへ渡し、2秒以上の無音を除いて認識します。
発話ごとには切り分けません。時刻は無音を除く前の位置に戻して記録します。
無音から作られた誤った文が次の区間に連鎖するのを防ぐため、前のテキストは文脈に使いません。
その代わり、約30秒の認識窓をまたぐ箇所では表記や文のつながりが不安定になることがあります。
Whisperによる出力の区切りと単語時刻はCSVに残し、本文はTXTにまとめます。
旧方式で処理したセッションは再投入すると、文字起こしと、それに依存するAIラベルが再処理の対象になります。
ZIPの再作成だけでは音声認識は再実行されません。

信頼度が低い文、発話のない時間に入った文、長さに対して文字が極端に少ない文があると、
自動確認に「文字起こしの誤認識の疑い」を表示します。処理は止まらないので、該当箇所を確認してください。

認識後、各認識区間と各単語に対して、重なる発話IDを `speech_segments` に `|` 区切りで記録します。
`speech_segment` は最も長く重なる発話のIDです。対応がなければ0とし、認識テキストは残します。
`confirmed_ms` は重なる発話のうち最後の確定時刻です。
`transcribe_ms` は認識開始から結果を取得するまでの累積時間、
`received_ms` は音声全体の長さにその累積時間を加えたオフライン処理の受信時刻です。
映像との対応には `start_ms` と `end_ms` を使用します。

## 動きのないクリップ

比較用に、動きのあるクリップの2割を目標として、動きのない3秒のクリップを選びます。
まず動きのあるクリップから前後1秒以上離れた区間を探し、足りない分は余白なしで補います。
それでも足りない場合は、自動確認に件数と目標を表示します。
旧方式で処理したセッションは再投入すると、クリップ切出しと背景除去が再処理の対象になります。

## 読み込み方

`manifest.json` にセッションID、参加者ID、fps、音声サンプルレート、除外区間、ファイル一覧を記録します。
各セッションのフォルダ名はIDです。時刻はセッション先頭からのミリ秒で、元の時刻を維持しています。

形式バージョン3では、学習対象を `sessions`、除外したセッションの管理情報だけを
`excluded_sessions` に記録します。どちらにも除外フラグ `excluded`、除外区間 `review_exclusions`、
全体状態 `status`、確認段階 `phase`、役割別の工程状態 `stages`、動画の時刻情報 `video_timing` が入ります。
工程状態はZIP作成時点の記録です。ZIP作成操作で手動レビューや工程の完了状態は変更しません。

「処理済み動画の確認」の「動画のずれ」で、同じ出来事が映る時刻を両動画で指定します。
各時刻を直接入力するか、再生位置を移動して片方ずつ設定し、「対応点を保存」を押します。
複数の対応点を時系列順に `anchors` に保存します。差はすべて聞き手から話し手を引いたミリ秒です。
例えば話し手が1000 ms、聞き手が1120 msなら `delta_ms` は +120 です。
`duration_delta_ms` は元動画の長さの差です。`playback_extremes` は同時再生中に1フレームを超えて
補正された再生位置の差の方向別最大値です。どちらも収録内容のずれを示す対応点とは区別します。
記録した差による自動補正は行いません。

| セッション内のファイル | 内容 |
| --- | --- |
| `samples.jsonl` | 背景除去に成功したクリップごとの映像・音声パスと対応範囲。パスはセッションフォルダ基準 |
| `speaker/video/30fps.mp4` | 話し手の30 fps動画。除外区間と重なるフレームは黒くし、音声は無音化 |
| `speaker/transcript.txt` | 認識処理の区切りや発話の間をまたいでつないだ書き起こし本文（UTF-8） |
| `speaker/audio.wav` | 16 kHz モノラル音声。除外区間は無音 |
| `speaker/speech.csv`、`transcript.csv`、`words.csv` | 発話区間、文と単語の時刻・テキスト |
| `speaker/audio/voice.csv`、`speaker/video/normalize.csv` | 基本周波数（f0_hz）、音量、発話確率、話し手の30 Hz特徴量 |
| `listener/features/`、`listener/gaze/`、`listener/motion/` | 聞き手の特徴量、視線、遮蔽、動作 |
| `listener/clips.csv`、`listener/background.csv`、`listener/background/*.mp4` | 切り出し範囲、背景処理結果、30 fpsの背景除去済みクリップ |
| `listener/actions.json`、`labels.csv` | 完了したAI工程の動作観察と発話・反応の対応。clip_idで結合 |

各サンプルの `speaker_video` と `transcript` はセッション全体の動画と本文を指します。
除外区間がない場合は処理済みの話し手動画をそのまま収録します。除外区間がある場合は
映像を再エンコードし、無音化済みのWAVから音声トラックを作ります。
本文は時刻付きCSVから作るため、既存セッションもZIPを再作成すれば収録できます。
**本文には除外区間の発話も含まれます。** 除外による削除や改行はありません。
`speaker/transcript.csv`、`speaker/words.csv`、`speaker/speech.csv` は元の全行を順番どおり残します。
除外区間と少しでも重なる行は `excluded=1`、それ以外は `excluded=0` です。
除外を適用して学習する場合は、CSVで `excluded=0` の行だけを選んでください。
新しい文字起こし処理では、除外前の全文もセッション内の `speaker/transcript/*-transcript.txt` に保存します。

フレームは1始まりで終端を含みます。音声サンプルは0始まりで終端を含みません。
音声の方が短い場合は音声末尾で範囲を切ります。除外区間と重なるクリップと解析フレームは省きます。
除外クリップの動作・ラベルと、対応する発話が除外区間に重なるラベルも省きます。
背景除去に失敗したクリップは背景処理結果で確認できます。元動画や顔の切り抜き画像は収録しません。

ZIPを展開後、次の例で各クリップと対応するPCM音声を読み込めます。

```python
import json
import wave
from pathlib import Path

root = Path("展開先")
for session in json.loads((root / "manifest.json").read_text(encoding="utf-8"))["sessions"]:
    folder = root / session["id"]
    with wave.open(str(folder / "speaker/audio.wav"), "rb") as audio:
        for line in (folder / "samples.jsonl").read_text(encoding="utf-8").splitlines():
            sample = json.loads(line)
            video = folder / sample["video"]
            audio.setpos(sample["audio_start_sample"])
            pcm = audio.readframes(sample["audio_end_sample"] - sample["audio_start_sample"])
            print(video, len(pcm))
```
