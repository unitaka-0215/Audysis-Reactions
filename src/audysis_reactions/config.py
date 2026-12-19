"""設定を変更したら、APIとworkerを再起動してください。"""

# True: 動作観察（VLM）と発話・行動の分類・対応付け（LLM）を実行
# False: 両工程をスキップ。視線推定・クリップ切出し・背景除去は実行
ENABLE_AI_LABELING = False
