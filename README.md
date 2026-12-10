# AivisSpeech Engine Rust

[AivisSpeech Engine](https://github.com/Aivis-Project/AivisSpeech-Engine) の非公式 Rust 移植版です。Windows x64 上で、ローカルの通常 AIVMX 音声モデルを使って日本語を WAV に合成できます。移植・動作比較の参照元は公式 Python 版 [1.3.1](https://github.com/Aivis-Project/AivisSpeech-Engine/releases/tag/1.3.1) の [3e30eb96cbdeae0fb0d0493386be1e80c51dab56](https://github.com/Aivis-Project/AivisSpeech-Engine/commit/3e30eb96cbdeae0fb0d0493386be1e80c51dab56) です。

`game` は通常 AIVMX に加え、量子化、モデルマージ、キャッシュ管理、署名・暗号化パックを備えます。[`main` ブランチ](https://github.com/sugarkwork/aivisspeech-engine-rust-community/tree/main) は通常 AIVMX の音声合成向けです。

通常モードは `/speakers`、`/audio_query`、`/synthesis` などの公式互換エンドポイントを備えます。通常 AIVMX は Style-Bert-VITS2 標準と JP-Extra の CPU 合成を確認しています。公式エディターとの連携と全 API の互換性は未検証です。

## Windows x64 での準備

Git、PowerShell 7.2 以降、Rust stable の MSVC ターゲット（rustc 1.100.1 で検証）、Visual Studio 2022 の C++ ビルドツールと Windows SDK、CMake 3.5 ポリシー互換を指定できる CMake が必要です。x64 Developer PowerShell で、使うブランチのルートを開きます。Cargo は crates.io と固定済み Git 依存を取得します。初回の依存取得にはネット接続が必要です。

| 配置先 | 取得・配置方法 |
| --- | --- |
| `assets/voice.aivmx` | [AivisHub](https://hub.aivis-project.com/) などから、利用条件を確認した通常 AIVMX を取得して配置します。 |
| `assets/bert/` | [日本語 BERT の固定版](https://huggingface.co/tsukumijima/deberta-v2-large-japanese-char-wwm-onnx/tree/5e5cc2b628d083d0a815c4d4a4c3fe84a414f8ed) から `model_fp16.onnx` と `tokenizer.json` を取得します（CC BY-SA 4.0）。Git LFS のポインタでなく実ファイルを保存します。 |
| `assets/tsqyomi/v6/` | [tsqyomi モデルの固定版](https://huggingface.co/tsukumijima/tsqyomi-models/tree/917a89d2c93420d1c43213c1e0232b25f7a6aa5f/v6) から `metadata.json`、`model.onnx`、`tokenizer.json` を取得します（モデルカードの表記は MIT）。 |
| `assets/open_jtalk_dic/` | [pyopenjtalk-plus 0.4.1.post10](https://pypi.org/project/pyopenjtalk-plus/0.4.1.post10/#files) の `pyopenjtalk_plus-0.4.1.post10-cp312-cp312-win_amd64.whl` を ZIP として展開し、`pyopenjtalk/dictionary/` をこの名前で配置します。直下に `sys.dic` と `COPYING` があることを確認してください。辞書の取り出しに Python のインストールは不要です。 |
| `assets/naist-jdic/` | [jpreprocess 0.13.2 の naist-jdic アーカイブ](https://github.com/jpreprocess/jpreprocess/releases/download/v0.13.2/naist-jdic-jpreprocess.tar.gz) を展開し、`metadata.json` と `dict.da` のあるディレクトリを配置します。 |
| `assets/onnxruntime.dll` | [ONNX Runtime 1.24.4](https://github.com/microsoft/onnxruntime/releases/tag/v1.24.4) の `onnxruntime-win-x64-1.24.4.zip` を展開し、`lib/onnxruntime.dll` を配置します。 |
| `assets/pyopenjtalk_plus-0.4.1.post10/` | [pyopenjtalk-plus 0.4.1.post10 のソース配布](https://pypi.org/project/pyopenjtalk-plus/0.4.1.post10/#files) を展開します。`lib/open_jtalk/src` があるディレクトリを配置します。 |

各モデルの利用・改変・再配布条件は配布元で確認してください。音声モデルによっては、変換やパックへの同梱にも許諾が必要です。このリポジトリのライセンスは別途取得するモデル、辞書、ランタイムに適用されません。

## CPU 版ビルドと通常 AIVMX の発話

```powershell
$env:DOCS_RS = '1'
$env:JPREPROCESS_WORKDIR = (Resolve-Path 'assets/naist-jdic').Path
cargo build --release --locked --manifest-path engine/Cargo.toml

$ojt = (Resolve-Path 'assets/pyopenjtalk_plus-0.4.1.post10/lib/open_jtalk/src').Path
cmake -S engine/native-lattice -B build/lattice -G 'Visual Studio 17 2022' -A x64 "-DOJT_SRC=$ojt" '-DCMAKE_POLICY_VERSION_MINIMUM=3.5'
cmake --build build/lattice --config Release --target aivis-lattice
```

バイナリは `engine/target/release/aivisspeech-engine-rust.exe` と `build/lattice/Release/aivis-lattice.exe` に生成されます。実行時の Python は不要です。次を同じ PowerShell で実行すると、ループバックの API が起動します。

```powershell
$env:ORT_DYLIB_PATH = (Resolve-Path 'assets/onnxruntime.dll').Path
$env:AIVIS_RS_DEVICE = 'cpu'
$env:AIVIS_RS_MODEL_LIFECYCLE = '0'
$env:AIVIS_PILOT_TOKEN = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
$server = Start-Process -FilePath 'engine/target/release/aivisspeech-engine-rust.exe' -ArgumentList @(
    'serve-tsqyomi', 'assets/bert/model_fp16.onnx', 'assets/bert/tokenizer.json',
    'assets/voice.aivmx', '28080', 'build/lattice/Release/aivis-lattice.exe',
    'assets/open_jtalk_dic', 'assets/tsqyomi/v6'
) -PassThru -WindowStyle Hidden -RedirectStandardError 'engine.log'
```

`engine.log` に `local_tts_ready` が出たら、同じ PowerShell からスタイル ID を取得し、WAV を保存します。

```powershell
$base = 'http://127.0.0.1:28080'
$headers = @{ Authorization = "Bearer $env:AIVIS_PILOT_TOKEN" }
$speakers = @(Invoke-RestMethod -Uri "$base/speakers" -Headers $headers)
$style = $speakers[0].styles[0].id
$text = [Uri]::EscapeDataString('今日はいい天気ですね。')
$query = Invoke-RestMethod -Method Post -Uri "$base/audio_query?speaker=$style&text=$text" -Headers $headers
Invoke-WebRequest -Method Post -Uri "$base/synthesis?speaker=$style" -Headers $headers `
    -ContentType 'application/json; charset=utf-8' -Body ($query | ConvertTo-Json -Depth 100 -Compress) `
    -OutFile 'voice.wav'
Stop-Process -Id $server.Id
Remove-Item Env:AIVIS_PILOT_TOKEN
```

CUDA を使う場合は、エンジンの Cargo ビルドに `--features cuda` を追加し、`AIVIS_RS_DEVICE=cuda` と GPU 版の `ORT_DYLIB_PATH` を指定します。GPU 版 ZIP のプロバイダー DLL と、版に合う NVIDIA ドライバー、CUDA、cuDNN が必要です。今回の公開候補で実機確認した構成は CPU 版です。[ONNX Runtime の CUDA 版ごとの要件](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## game の量子化・マージ・キャッシュ

| 形式 | 用途 |
| --- | --- |
| 通常 AIVMX（`.aivmx`） | 公式形式の単体モデル。`main` と `game` の通常モードで読み込みます。 |
| AIVMXPK v1（`.aivmx`） | `game` 独自の暗号化されていない単体モデル。広範囲 INT8 または選択 INT4 で重みを格納し、ロード時に FP32 へ展開します。公式 Engine 1.3.1 と aivmlib 1.2.2 では読み込めません。元の AIVMX は別に保管してください。 |
| 署名・暗号化パック（`.aivpk`） | 複数の音声をモデル別のパスフレーズで保護できる配布形式。`game` の `serve-game-pack` が読み込みます。 |

```powershell
cargo build --release --locked --manifest-path utilities/aivmx-quantize/Cargo.toml
$quantize = 'utilities/aivmx-quantize/target/release/aivmx-quantize.exe'
& $quantize int8-wide 'assets/voice.aivmx' 'assets/voice-int8.aivmx'
& $quantize int4-selected 'assets/voice.aivmx' 'assets/voice-int4.aivmx'
```

実測例では、通常 AIVMX 188.52 MiB の標準 JVNV-F1 が広範囲 INT8 で 51.40 MiB、選択 INT4 で 40.15 MiB になりました。サイズはモデル単体の値です。削減量と音質の変化はモデルに依存するため、配布前に使用する声とスタイルで試聴してください。[量子化の詳細](utilities/aivmx-quantize/README.md)

通常モードでマージを使うには、起動前に `AIVIS_RS_MODEL_REGISTRY` に登録 JSON のパスを指定します。起動時に渡すモデルの ID は `voice` です。以下の絶対パスを手元のモデルに置き換え、構造に互換性があり利用条件が許すモデルだけを登録します。

```json
{
  "voices": { "second": "C:/voices/second.aivmx" },
  "mix_allowed": ["voice", "second"]
}
```

`POST /v1/mixes` は `{"model_a":"voice","model_b":"second","ratio_b":0.25}` のような JSON を受け、応答の `voice` を `POST /v1/synthesize` の `{"voice":"…","text":"こんにちは。"}` で参照できます。認証は通常モードと共通です。軽量モデルは復元した重みをマージします。キャッシュは既定 2 件で `AIVIS_RS_MODEL_CACHE_CAP` を 1〜4 に設定でき、`GET /v1/cache` で状態を確認できます。追い出されたマージ音声は同じ条件の `POST /v1/mixes` で作り直せます。

## 署名・暗号化パックを作って発話する

ルートで以下を実行します。`assets/second.aivmx` に、配布と変換が許された 2 つ目の通常 AIVMX を用意してください。1 つ目には直前に作った選択 INT4 を使います。CLI は対応する通常 AIVMX を選択 INT4 に変換して格納でき、変換済みモデルを使う場合は選択 INT4 が必要です。

```powershell
cargo build --release --locked --manifest-path voice-pack/Cargo.toml
$packTool = 'voice-pack/target/release/aivis-voice-pack.exe'
$secrets = Join-Path $env:LOCALAPPDATA ('AivisSigning-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $secrets | Out-Null
$signingKey = Join-Path $secrets 'signing.seed'
$publicKey = Join-Path (Resolve-Path 'assets').Path 'game-public.key'
& $packTool keygen $signingKey $publicKey
& $packTool pack --signing-key $signingKey --output 'assets/game.aivpk' `
    --input guide 'assets/voice-int4.aivmx' --input rival 'assets/second.aivmx' --password-source prompt
& $packTool verify $publicKey 'assets/game.aivpk'
$env:AIVIS_GAME_PACK_PUBLIC_KEY = $publicKey
cargo build --release --locked --manifest-path engine/Cargo.toml
```

Ed25519 の署名秘密鍵はビルド用の保護されたディレクトリに保管し、配布しないでください。信頼する公開鍵をビルド時に埋め込みます。パック作成時のプロンプトには、音声ごとに異なる強いパスフレーズを入力します。自動ビルドでは `--password-source stdin` を使い、モデルの登録順に専用 stdin パイプから 1 行ずつ渡すこともできます。パスフレーズはアンロック用です。以下で起動ごとに生成する API トークンは、ランチャーがローカル API に接続するための別の値です。どちらもログに出力しないでください。

通常モードを停止した状態で、同じ PowerShell から起動します。`ORT_DYLIB_PATH` と `AIVIS_RS_DEVICE` は CPU の例と同じです。ランチャーはプロセスごとの API トークンを専用 stdin パイプで渡します。保護モードは `127.0.0.1` にバインドします。

```powershell
$token = [Convert]::ToBase64String([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
$token = $token.TrimEnd('=').Replace('+', '-').Replace('/', '_')
$start = [Diagnostics.ProcessStartInfo]::new((Resolve-Path 'engine/target/release/aivisspeech-engine-rust.exe').Path)
$start.WorkingDirectory = $PWD.Path
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.RedirectStandardInput = $true
$start.StandardInputEncoding = [Text.UTF8Encoding]::new($false)
@('serve-game-pack', 'assets/bert/model_fp16.onnx', 'assets/bert/tokenizer.json',
  'assets/game.aivpk', '28080', 'build/lattice/Release/aivis-lattice.exe',
  'assets/open_jtalk_dic', 'assets/tsqyomi/v6') | ForEach-Object { $start.ArgumentList.Add($_) }
$server = [Diagnostics.Process]::Start($start)
$server.StandardInput.WriteLine($token)
$server.StandardInput.Close()
```

起動時に `local_tts_ready` が出たら、`guide` をアンロックして WAV を作り、音声をロックします。

```powershell
$base = 'http://127.0.0.1:28080'
$headers = @{ Authorization = "Bearer $token" }
Invoke-RestMethod "$base/v1/pack/models" -Headers $headers
$password = Read-Host 'guide のパスフレーズ' -MaskInput
try {
    Invoke-WebRequest -Method Post "$base/v1/pack/unlock/guide" -Headers $headers `
        -ContentType 'application/octet-stream' -Body ([Text.Encoding]::UTF8.GetBytes($password))
} finally {
    Remove-Variable password
}
Invoke-WebRequest -Method Post "$base/v1/synthesize" -Headers $headers `
    -ContentType 'application/json; charset=utf-8' `
    -Body (@{ voice = 'guide'; text = '今日はいい天気ですね。' } | ConvertTo-Json -Compress) `
    -OutFile 'pack-voice.wav'
Invoke-RestMethod -Method Post "$base/v1/pack/lock" -Headers $headers
Stop-Process -Id $server.Id
Remove-Variable token, headers
```

署名と信頼済み公開鍵で改ざんを検証し、指定された音声だけを復号します。同時にアンロックできるのは 1 音声です。ロックまたは期限切れでモデルをアンロードします。既定は 300 秒で、`AIVIS_GAME_PACK_TTL_SECONDS` に 1〜3600 秒を指定できます。保護モードでモデルのマージはできません。クライアントに埋め込んだパスフレーズや復号済みデータは、端末を管理する利用者による取得を完全には防げません。[音声パックの仕様](voice-pack/GAME-PACK-SPEC.md)

## 配布条件

エンジンの独自部分は [LGPL-3.0-only](LICENSE) です。上流コードと同梱する第三者コードには各ファイルに対応する条件が適用されます。ソースの再配布時は対象のライセンス文と著作権・改変の表示を保持してください。バイナリを再配布する場合は、適用される LGPL/GPL の対応ソースなどの条件と、依存ライブラリごとの通知・条件を確認してください。リポジトリに含まれるのはソースとライセンス通知です。[出典と適用範囲](NOTICE.md)
