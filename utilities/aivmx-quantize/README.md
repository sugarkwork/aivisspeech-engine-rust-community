# aivmx-quantize 0.1.0

Style-Bert-VITS2／JP-Extra の通常 AIVMX を、対応する Rust Aivis エンジン向けの軽量保存形式に変換する Windows x64 CLI です。変換には Python、ONNX Runtime、GPU、ネットワーク接続は不要です。エンジンは読み込み時に重みを FP32 に復元します。モデルをロードするエンジンには `AIVMXPK v1` の対応が必要です。

## 使い方

```powershell
.\aivmx-quantize.exe --help
.\aivmx-quantize.exe int8-wide .\voice.aivmx .\voice-int8-wide.aivmx
.\aivmx-quantize.exe int4-selected .\voice.aivmx .\voice-int4-selected.aivmx --json
```

`--json` は対象テンソルの名前、保存方式、元バイト数とファイル容量を標準出力に出します。出力先の親フォルダを作成してから実行してください。既存ファイルと同じ名前の出力や、既にパックした入力はエラーになります。書き込みとフラッシュが完了してから出力を確定します。

| モード | 既存検証で使った範囲 |
| --- | --- |
| `int8-wide` | 対象の Conv・ConvTranspose・MatMul・Gemm の重みを INT8。それ以外の適格テンソルを FP16 |
| `int4-selected` | flow の FFN 重みを INT4、残りの対象カーネル重みを INT8。それ以外の適格テンソルを FP16 |

対象は最上位 ONNX グラフの inline FP32 initializer のうち 4 KiB 以上、rank 2 以上で、有限かつ値の絶対値が 65504 以下のものです。名前が `/dp/`、`/sdp/`、`/dec/conv_post/` で始まる演算への重みは整数化から外し、適格なら FP16 にします。名称から保護対象を判別できないグラフや、選んだ整数方式に該当するテンソルがないグラフは拒否します。対称量子化は128要素ごとで、最近接偶数に丸めます。その他の重み、グラフ、話者・スタイルなどのメタデータは元のバイト列を保存します。

入力上限は384 MiB、メタデータは AIVM manifest 1.0 です。外部データ・分割テンソル・疎テンソル・入れ子グラフ・学習グラフは対象外です。構造、メタデータ、重み領域を検査します。対応エンジンでの動作を確かめるには、変換後のファイルを実際の読み込み経路で合成してください。

## 通常 AIVMX を作るとき

- SBV2 の `.safetensors` からは、Style-Bert-VITS2 のエクスポーターで音声推論用 ONNX を作ります。標準 JVNV-F1 ではチェックポイントの再エクスポートと合成を確認済みです。公式1.3.1の依存に対応する `convert_onnx.py --aivmx` もあります。[固定版コンバーター](https://github.com/zunan-islands/Style-Bert-VITS2/blob/2ab7678425bb47aad033a2774384282457812/convert_onnx.py)
- すでに ONNX があれば、既存の `aivmlib.exe create-aivmx` で、設定・スタイルと話者情報を付けて通常 AIVMX にできます。AivisSpeech 1.3.1 と同じ aivmlib 1.2.2 の CLI ランチャーで動作確認済みです。入力は ONNX で、チェックポイントからの書き出しは先に行います。[aivmlib](https://github.com/Aivis-Project/aivmlib)
- 通常 AIVMX が用意できた時点で、このユーティリティを使って配布・保存用の `AIVMXPK v1` を作ります。公式1.3.1同梱の aivmlib ではパック形式を読み込めません。

ゲームで互換性のあるモデルを任意比率で混ぜる場合は、対応 Rust エンジンの既存経路で各モデルを FP32 に復元してから混ぜます。整数値の直接マージはこの CLI の対象外です。

## Windows でのビルド

Rust MSVC 版と Visual Studio の C++ Build Tools および Windows SDK が必要です。x64 Developer PowerShell を開き、このフォルダで実行します。

```powershell
.\build-release.ps1 -Test
Get-FileHash .\target\release\aivmx-quantize.exe -Algorithm SHA256
```

依存クレートがキャッシュ済みなら `-Offline` を指定できます。ビルド時の EXE は `target\release`（`CARGO_TARGET_DIR` 指定時はその下の `release`）です。検証時は rustc 1.100.1、MSVC 14.44.35207、SDK 10.0.28000.0 で確認しました。依存のバージョンは `Cargo.lock` を参照してください。同じツールチェーンとビルド条件を使うと、別の出力ディレクトリでも同じ EXE を再生成できます。第三者のコードに関する通知は `THIRD-PARTY-NOTICES.md` にあります。
