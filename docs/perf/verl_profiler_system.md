# verl プロファイラシステム

最終更新日: 2025/08/18.

## アーキテクチャ

verl プロファイラシステムのアーキテクチャは以下の通りです。

![verl-profiler-arch](https://raw.githubusercontent.com/eric-haibin-lin/verl-community/2bc7ed0ba2f37f21707bfac3b241eca4b86d1bc6/docs/verl_profiler_arch.png)

単一のコントローラレベルでいくつかの共通設定を行うためのグローバルプロファイラとツール設定が存在し、以下の項目を決定します。

- `tool`: 使用するツール
- `steps`: プロファイリング対象のステップ
- `save_path`: 結果の保存パス

各ロールの動作をプロファイルするためにツールが必要な場合、ロールレベルでの設定が必要になります。

- `tool`: 使用するツール
- `enable`: このロールでプロファイリングを有効にするかどうか
- ランク情報: プロファイルまたはログ出力を実行するランクを決定するための `all_ranks` および `rank`

ロールレベルでのツール設定には、nsys プロファイラにおける `discrete` モードのような、制御すべき詳細な動作が存在します。

すべてのロールはプロファイラ設定を持ち、デフォルトでは、ロールアウト、参照 (ref)、報酬 (reward) モデルは Actor の動作に従います。

## 新しいプロファイリングツールの追加方法

新たに追加するプロファイリングツールは、可能な限り既存の API を再利用する必要があります。

1. **ツールを使用するかどうか**のロジック: `tool == [new tool]`。
2. グローバルおよびローカルのツール設定を `ppo_trainer.yaml`/`ppo_megatron_trainer.yaml` および各 `[role].yaml` の `global_tool_config.[new tool]` および `tool_config.[new tool]` の下にそれぞれ追加します。
3. ツール設定は `verl/utils/profiler/config.py` で実装し、`BaseConfig` クラスを継承する必要があります。
4. `global_profiler.global_tool_config.[new tool]` の設定と結果の保存ロジック（ロールレベルのプロファイルにも保存可能）を使用して、プロファイリングツールの初期化ロジックを実装します。
5. ロール関数のレベルでのプロファイリングについては、`nvtx_profiler.py` 内の nsys プロファイラの方法に従い、`DistProfiler` を継承するプロファイラクラスを実装し、`verl/utils/profiler/__init__.py` に新しいプロファイラをインポートしてください。
6. 他のユーザーが便利に使えるように、単体テストとサンプルを追加します。