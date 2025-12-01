# NVIDIA Nsight Systems の verl におけるプロファイリング

最終更新日: 2025/06/20.

このガイドでは、verl のトレーニング実行をプロファイリングするために NVIDIA Nsight Systems を使用する方法について説明します。

## 設定

verl におけるプロファイリングは、トレーナー設定ファイル（`ppo_trainer.yaml` や `dapo_trainer.yaml` のような他のファイル）内のいくつかのパラメータを通じて設定できます。

### 前提条件

Nsight Systems のバージョンは重要です。使用したバージョンについては、`docker/Dockerfile.vllm.sglang.megatron` を参照してください。

### グローバルプロファイリング制御

verl には 1 つのコントローラプロセスと複数のワーカープロセスが存在します。コントローラとワーカーの両方のプロセスをプロファイリングできます。コントローラプロセスはクラスタ内の任意のノードで実行できるため、ロギングにはコントローラプロセスのノードホスト名とプロセス ID を示すメッセージが出力されます。

`global_profiler` では、プロファイラ動作を制御する 3 つの新しい設定項目があります。

* **`global_profiler.steps`**: プロファイリングを実行するステップ番号のリストです。例えば、`[1, 2, 5]` はステップ 1、2、5 をプロファイルします。`null` はプロファイリングなしを意味します。

* **`global_profiler.profile_continuous_steps`**: これが `true` であり、かつ次の `global_profiler.discrete==False` の場合、`global_profiler.steps` 内の連続するステップは 1 つのデータベースにまとめられます。例えば、上記のステップ 1 と 2 は 1 つのデータベースに、ステップ 5 は別のデータベースに格納されます。これが `false` の場合、各ステップは少なくとも 1 つのデータベースを占有します。この設定の目的は、ステップ間のプログラムの動作を観察することです。

コントローラノードおよびワーカーノードでの Nsys オプションは、`global_profiler.global_tool_config.nsys` で設定されます。

* **`global_profiler.global_tool_config.nsys.controller_nsight_options`**: この設定グループは単一のコントローラ用です。この設定グループ内のすべてのフィールドは、Ray がコントローラプロセスを開始するときに Nsight Systems に渡されます。`ppo_trainer.yaml` は実用的な例を提供します。ユーザーは詳細を確認するために [Nsight Systems マニュアル](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) および [Ray ユーザーガイド](https://docs.ray.io/en/latest/ray-observability/user-guides/profiling.html) を参照できます。
* **`global_profiler.global_tool_config.nsys.worker_nsight_options`**: この設定グループはワーカープロセス用です。同様に、この設定グループ内のすべてのフィールドは、Ray がコントローラプロセスを開始するときに Nsight Systems に渡されます。キャプチャ範囲は、プロファイラがいつ開始・停止するかを制御するために使用されます。そのため、`capture-range: "cudaProfilerApi"` は固定されており変更されません。ユーザーは正確な計算に基づいて `capture-range-end` を変更するか、`null` のままにすることができます。

### ワーカープロセスプロファイリング

verl は、_Actor_、_Ref_、_Rollout_、_Critic_、_Reward_ といった複数の RL ロールを管理しており、これらは異なる Worker クラスで実装されています。これらのワーカーは 1 つの Ray Actor にまとめられ、プロセスグループ内で実行されます。各 RL ロールには、`profiler` という独自のプロファイリング設定グループがあり、以下の 3 つのフィールドで構成されています。

* **`all_ranks` および `ranks`**: `all_ranks` が `True` に設定されている場合、すべてのランクがプロファイルされます。`False` に設定されている場合、`ranks` がプロファイルされます。デフォルトでは、verl はプロセスごとの ` worker_process_<PID>.<RID>.nsys-rep` ファイルとしてトレーニングプロセス全体をプロファイルします。PID はプロセス ID、RID はキャプチャ範囲 ID です。
* **`discrete`**: `False` に設定されている場合、1 つのトレーニングステップ内のすべてのロールのアクションが 1 つのデータベースにダンプされます。`True` に設定されている場合、`DistProfiler.annotate` によってアノテーションが付けられたアクションが離散的なデータベースにダンプされます。この場合、各ロールのアクションが 1 つの `<RID>` を占有します。
* **Verl Collocate モード**: verl は 2 つの Worker サブクラスを 1 つの Worker Actor に結合できます。この場合、結合されたワーカーが一貫した `discrete` 設定を持つようにユーザーは注意する必要があります。Nsight Systems プロファイラは、いずれの場合もデータベースをダンプするために `torch.cuda.profiler.start()` と `stop()` のペアを使用します。

### プロファイリングデータの場所

デフォルトでは、`*.nsys-rep` ファイルは各ノードのディレクトリ `/tmp/ray/session_latest/logs/nsight/` に保存されます。Ray マニュアルによると、このデフォルトディレクトリは変更できません。[&#34;ただし、Ray はデフォルト設定の `--output` オプションを保持します&#34;](https://docs.ray.io/en/latest/ray-observability/user-guides/profiling.html)。

一部のユーザーはこれが不便だと感じるかもしれませんが、Ray は何百ものプロセスを開始する可能性があり、ファイルを 1 つの中央の場所に保存しようとすると大規模なネットワークファイルシステムへの負荷がかかるため、これは理解できることです。

## 使用例

特定のコンポーネントとステップのプロファイリングを有効にするには、`ppo_trainer.yaml` を次のように変更します。

### プロファイラの無効化

```yaml
    profiler:
        steps: null # プロファイルを無効化
```

### プロファイラを有効にし、1 つのトレーニングステップに 1 つのデータベースを使用

```yaml
    global_profiler:
        steps: [1, 2, 5]
        discrete: False
    actor_rollout_ref:
        actor:
            profiler:
                enable: True
                all_ranks: True
        # rollout & ref は actor の設定に従う
    critic:
            profiler:
                enable: True
                all_ranks: True
    reward_model:
            profiler:
                enable: True
                all_ranks: True
```

### プロファイラを有効にし、1 つのトレーニングステップに複数のデータベースを使用

```yaml
    profiler:
        steps: [1, 2, 5]
        discrete: True
```

## プロファイリング出力

プロファイリングが有効になると、verl は指定されたコンポーネントとステップの Nsight Systems プロファイルを生成します。プロファイルには以下が含まれます。

- CUDA カーネルの実行
- メモリ操作
- CPU-GPU 同期
- 主要な操作の NVTX マーカー

Nsight Systems はマルチレポートビューをサポートしており、複数のデータベースを一緒​​に開くことができます。このモードでは、異なるプロセスとステップを単一のタイムライン上に揃えて、分析を改善できます。