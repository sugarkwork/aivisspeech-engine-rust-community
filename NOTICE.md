# ソースの出典・適用ライセンス

| 範囲 | 出典とライセンス |
| --- | --- |
| 本プロジェクトの独自エンジン実装・文書・音声パック／量子化 CLI の独自実装 | [LGPL-3.0-only](LICENSE)。この指定は上流から取り込んだ部分と第三者のライセンス通知を変更しません。 |
| `engine/src/local_api/official/openapi.json` と公式 Engine 由来の移植部分 | [AivisSpeech Engine 1.3.1](https://github.com/Aivis-Project/AivisSpeech-Engine/commit/3e30eb96cbdeae0fb0d0493386be1e80c51dab56) の LGPL v3。API スナップショットのタイトルに非公式版であることを追記しています。[上流の LGPL v3 原文](licenses/AivisSpeech-Engine-LGPL-3.0.txt)・[参照される GPL v3 原文](licenses/GPL-3.0.txt) |
| `runtime/sbv2/` の SBV2 実装 | [neodyland/sbv2-api の 52297daa33fe35f766e0833f563abb876ca9e172](https://github.com/neodyland/sbv2-api/commit/52297daa33fe35f766e0833f563abb876ca9e172) が元で、AIVMX や本エンジンとの接続用に改変されています。[tuna2134 および neodyland の MIT 通知](runtime/sbv2/LICENSE.md) |
| `runtime/sbv2/crates/sbv2_core/src/jtalk.rs` の Style-Bert-VITS2 由来部分 | [Style-Bert-VITS2 の G2P 実装](https://github.com/litagin02/Style-Bert-VITS2/blob/master/style_bert_vits2/nlp/japanese/g2p.py) を参考にした Rust 実装。ファイル冒頭に保持した LGPL v3 の通知が適用されます。SBV2 の Cargo メタデータの MIT 表記と区別してください。 |
| `engine/src/local_api/official/kana_moras.txt` | 公式版で用いられるかな定義。Nagoya Institute of Technology の著作権と BSD 条項はファイル冒頭に保持しています。 |
| Open JTalk 補助プロセスと辞書 | 自作の補助プロセスをビルドする際は、別途取得した Open JTalk のコードをリンクします。[Open JTalk の通知](licenses/Open-JTalk-COPYING.txt)。Open JTalk UTF-8 辞書はアーカイブ内の `COPYING` を参照してください。ビルド時の naist-jdic は [naist-jdic の BSD-3-Clause 通知](https://github.com/jpreprocess/naist-jdic/blob/main/COPYING) を参照してください。 |
| 別途取得する依存 | Rust の依存と固定版は各 `Cargo.lock`、ONNX Runtime は [MIT ライセンス](https://github.com/microsoft/onnxruntime/blob/v1.24.4/LICENSE)、BERT・tsqyomi・音声モデルは各配布元の条件を参照してください。 |
| `voice-pack/` と `utilities/aivmx-quantize/` の依存 | 暗号化パック実装は独立して作られた同著者の実装を統合したものです。ゲーム用依存のライセンス原文と著作権表示は [パックの通知](voice-pack/THIRD-PARTY-NOTICES.md) と [量子化 CLI の通知](utilities/aivmx-quantize/THIRD-PARTY-NOTICES.md) を参照してください。 |
