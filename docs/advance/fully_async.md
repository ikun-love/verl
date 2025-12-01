```markdown
# レシピ: 完全非同期ポリシー・トレーナー

**著者:** `https://github.com/meituan-search`

最終更新日: 10/18/2025.

本ドキュメントは、Trainer と Rollouter を完全に分離し、非同期なサンプル生成とトレーニングをサポートする、完全非同期 PPO トレーニングシステムを紹介します。このシステムの下で、Qwen2.5-7B モデルを 128 GPU でトレーニングした際、結果に大きな影響を与えることなく、2.35倍～2.67倍のパフォーマンス向上を達成しました。

## 導入

### 背景

分離されたロールアウト（Rollout）とトレーニング（Train）のアーキテクチャは、コロケート（colocate）アーキテクチャと比較して、リソースをより柔軟に割り当て、より柔軟なトレーニングロジックを設計できるため、ロングテール問題によって引き起こされる GPU 利用率の低下やトレーニング効率の悪さといった問題に対処できます。
`one_step_off_policy` は、分離されたアーキテクチャを設計し、ロールアウトとトレーニングの間で非同期トレーニングを 1 ラウンド分実行することで、長いロールアウト時間を緩和し、トレーニング効率の向上を実現しました。
しかし、これは非同期トレーニングの 1 ラウンド分のデータを強制的に使用するため、柔軟性に欠け、トレーニング効率に対するロングテールの影響を完全に取り除くことはできません。
AReaL、Magistral、StreamRL、AsyncFlow などの他のフレームワークでは、分離されたアーキテクチャに基づいて非同期トレーニングとストリーミングトレーニングが実装され、効果を上げています。
私たちはこれらの手法に着想を得て VERL に実装しました。`fully_async_policy` は、非同期、ストリーミング、および**部分的ロールアウト**トレーニングをサポートします。
リソース割り当てやパラメータ同期頻度などのパラメータを適切に設定することで、`fully_async_policy` はトレーニング効率を大幅に向上させることができます。

> Magistral https://arxiv.org/abs/2506.10910
>
> AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language
> Reasoning https://arxiv.org/abs/2505.24298
>
> StreamRL: Scalable, Heterogeneous, and Elastic RL for LLMs with Disaggregated Stream
> Generation https://arxiv.org/abs/2504.15930
>
> AsyncFlow: An Asynchronous Streaming RL Framework for Efficient LLM Post-Training https://arxiv.org/abs/2507.01663
>

### 主な貢献

* **リソースの分離**: `hybrid_engine` とは異なり、Rollouter と Trainer は個別の計算リソースを使用し、それぞれが占有するリソースを個別に指定する必要があります。
* **並列生成とトレーニング**: Trainer がトレーニングしている間、Rollouter は新しいサンプルを生成し続けます。
* **マルチステップ非同期**: 1 ステップのオフポリシーと比較して、0.x ステップから複数ステップまでの非同期設定をサポートし、非同期ソリューションの柔軟性が向上しました。
* **NCCL パラメータ同期**: Rollouter と Trainer 間のパラメータ通信に NCCL 通信プリミティブを使用します。
* **ストリーム推論とトレーニング**: Rollouter はサンプルを 1 つずつ生成し、データ送信は単一サンプルを最小送信単位として使用します。
* **非同期トレーニングと鮮度制御**: パラメータ `async_training.staleness_threshold` を設定することで、古いパラメータによって生成されたサンプルを使用したトレーニングをサポートします。
* **PartialRollout（部分的ロールアウト）**: Rollouter の推論プロセスは、部分的ロールアウトロジックをサポートします。パラメータ同期中に `sleep() と resume()` ロジックを追加することで、進行中のロールアウトからサンプルを保存し、次のロールアウトでそれらを使用して、パラメータ同期中に進行中のタスクの完了を待つ時間を短縮します。

現在サポートされている使用モードは `megatron/fsdp+vllm` です。vllm は `AgentLoop` に基づいたサーバーモードを使用する必要があります。

## 設計

`fully_async_policy` の全体的なアーキテクチャを下記の図に示します。`fully_async_policy` は主に次の 4 つのパートで構成されます：Rollouter、MessageQueue、Trainer、および ParameterSynchronizer。

![fully_async_policy_structure](
https://github.com/ArronHZG/verl-community/blob/recipe/async_policy/docs/fully_async_policy_structure.svg?raw=true)

1. Rollouter はサンプルを 1 つずつシーケンスを生成し、鮮度（freshness）によって生成速度が制御されながら、生成されたサンプルを MessageQueue に格納します。
2. MessageQueue は、Rollouter によって生成されたサンプルを一時的に保存するために使用されます。
3. Trainer は MessageQueue からサンプルを 1 つずつフェッチします。`require_batches*ppo_mini_batch_size` 個のサンプルをフェッチした後、トレーニングを実行します。`async_training.trigger_parameter_sync_step` 回分のトレーニングを終えると、Rollouter とのパラメータ同期がトリガーされます。
4. ParameterSynchronizer は、NCCL を使用した同期的なパラメータ同期機能を実装します。

ベースとなるスキームと比較して利点が得られる根拠は、コロケートの場合、ロールアウトにより多くのリソースを投入しても、ロングテールサンプルによって生じるアイドル状態を解消できない点にあります。
リソースを分離した後、ロールアウトにかかる時間とトレーニングにかかる時間が以前よりも長くなる可能性があります（使用リソースが少なくなるため）が、それらの時間消費の重複がエンドツーエンドの所要時間を短縮します。

![fully_async_policy_revenue](
https://github.com/ArronHZG/verl-community/blob/recipe/async_policy/docs/fully_async_policy_revenue.svg?raw=true)

## 使用方法

### パラメータ説明

| スーパーパラメータ | 意味 |
|-----------------------------------------------|------------------------------------------------------------------------------------------------|
| `trainer.nnodes`                              | Trainer ノード数 |
| `trainer.n_gpus_per_node`                     | Trainer のノードあたりの GPU 数 |
| `rollout.nnodes`                              | Rollouter ノード数 |
| `rollout.n_gpus_per_node`                     | Rollouter のノードあたりの GPU 数 |
| `data.train_batch_size`                       | 完全非同期戦略では、この値は有効ではありません（デフォルトは 0）。 |
| `data.gen_batch_size`                         | 完全非同期戦略では、ストリーミングサンプル生成ロジックを使用します（デフォルトは 1）。 |
| `rollout.total_rollout_steps`                 | ロールアウトサンプルの総ステップ数 |
| `rollout.test_freq`                           | Rollouter が検証を実行する前にパラメータを更新する回数 |
| `actor_rollout_ref.actor.ppo_mini_batch_size` | `ppo_mini_batch_size` は、すべてのワーカー/GPU にわたるグローバルな数です。 |
| `async_training.require_batches`              | FullyAsyncTrainer が一度にフェッチする `ppo_mini_batch_size` の数。 |
| `async_training.trigger_parameter_sync_step`  | FullyAsyncTrainer がパラメータ同期を実行する前にローカルで実行する更新回数を示します。 |
| `async_training.staleness_threshold`          | 鮮度（Freshness）制御。 |
| `async_training.partial_rollout`              | partial_rollout を実行するかどうか。 |
| `async_training.use_rollout_log_probs`        | ロールアウトによって生成された `log_probs` を使用するかどうか。 |
| `async_training.compute_prox_log_prob`        | トレーニングフェーズ中にトレーニングモデルのパラメータを使用して `log_prob` を計算するかどうか。 |

**補足説明:**

* `rollout.total_rollout_steps`

  コロケートと比較すると、`data.train_batch_size` に `step` を掛けることで数量を合わせることができます:
  `rollout.total_rollout_steps = data.train_batch_size * step`.

* `async_training.trigger_parameter_sync_step`

  完全非同期戦略では、Trainer が実行するローカル更新の回数（つまり、`require_batches * ppo_mini_batch_size` 個のサンプルをフェッチする回数）を、Rollouter とのパラメータ同期の前に示します。
  Rollouter と Trainer の間のパラメータ同期が 2 回発生する間に、Trainer は `trigger_parameter_sync_step * require_batches * ppo_mini_batch_size` 個のサンプルを処理します。
  コロケートとの公平な速度比較を行うため、`trigger_parameter_sync_step` は
  `data.train_batch_size / (require_batches * ppo_mini_batch_size)` に設定する必要があります。

* `async_training.staleness_threshold`

  完全非同期戦略では、使用が許可される古いサンプル（stale samples）の最大割合を示します。

    * `staleness_threshold=0` は同期トレーニングを示します。
      Rollouter は 2 回のパラメータ更新の間に固定数のサンプルを生成し、そのサンプル数は次のとおりです:
      $$rollout\_num = (trigger\_parameter\_sync\_step*require\_batches*ppo\_mini\_batch\_size)$$
    * `staleness_threshold>0` は非同期トレーニングを示し、より柔軟な非同期呼び出しのために小数で設定できます。
      Rollouter は 2 回のパラメータ更新の間に、次の最大サンプル数を生成します:
      $$rollout\_num = (1+staleness\_threshold)*(trigger\_parameter\_sync\_step*require\_batches*ppo\_mini\_batch\_size) - num\_staleness\_sample $$

  `num_staleness_sample` は、前回のロールアウト中に過剰に生成された古いサンプル数です。

  これはストリーミングシステムであるため、ロールアウトは生成を続け、トレーナーは消費を続けます。Rollouter が遅い場合、Trainer はパラメータ同期を早めにトリガーし、Rollouter は実際に `rollout_num` 個のサンプルを生成しません。
  ロールアウトが十分に速い場合、`staleness_threshold` を 1 に設定すると、実質的に `one_step_off_policy` と同等になります。
  期限切れのサンプルが多すぎることがトレーニング精度に影響を与えるのを避けるため、この値は 1 未満に設定することを推奨します。

* `async_training.partial_rollout`

  `partial_rollout` は、`staleness_threshold>0` の場合にのみ実際に有効になります。

* `async_training.use_rollout_log_probs`

  強化学習アルゴリズムでは、`log_probs` はパラメータバージョンやトークンと暗黙的な相関関係を持っています。PPO/GRPO/DAPO などのアルゴリズムの設定により、重要度サンプリングを計算する際、アルゴリズムの正しさを保証するために、`old_log_prob` はロールアウトパラメータとトークンに対応する `log_probs` を使用して計算される必要があります。完全非同期戦略では、`old_log_prob` は Trainer 側ではなく Rollout 側で計算されることをデフォルトとしています。

* `async_training.require_batches`

  ストリーミングトレーニングでは、`require_batches` を 1 に設定し、必要な `ppo_mini_batch_size` 個のサンプルが生成された後にトレーニングを実行することを示します。
  実際のテストでは、一度に発行されるサンプル数が少ないと、データの分散順序により、トレーニングの不安定性や応答長の長期化を引き起こすことがわかりました。
  ここでは、ストリーミング分散のために `require_batches` を追加で提供し、一度にトレーニングに参加するサンプル数を制御します。

* `async_training.compute_prox_log_prob` (実験的)

  トレーニングプロセス中、トレーニングの後半段階でメトリクスや応答長が不安定になることが観察されました。この問題を軽減するために、重要度サンプリングと拒否サンプリングのために [Rollout Correction](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html) 技術を使用できます。Rollout Correction を利用するには、トレーニングエンジンを使用して `log_prob` を計算する必要があります。これにはこのスイッチを有効にする必要があります。
  さらに、`compute_prox_log_prob` と Rollout Correction がモード d（部分的ロールアウトを伴う非同期ストリームパイプライン）で有効になっている場合、私たちの実装は [Mathmatics of Rollout Correction](https://verl.readthedocs.io/en/latest/algo/rollout_corr_math.html) で説明されている `Decoupled PPO` に従います。

### サポートされるモード

1. オンポリシーパイプライン:
    1. **`trigger_parameter_sync_step=1`, `staleness_threshold=0`**
    2. Rollouter は一度に `require_batches*ppo_mini_batch_size` 個のサンプルを生成し、Trainer はこれらのサンプルをフェッチしてトレーニングを実行します。トレーニング完了後、Trainer と Rollouter はパラメータ同期を実行します。
    3. ロールアウトフェーズ中、ロングテールのサンプルはあるものの、ロールアウトサンプルが少ない場合、短いサンプルではアイドル状態のリソースを埋めることができず、一部のリソースの無駄遣いが発生します。
    4. 図 a のように動作します。

2. ストリームオフポリシーパイプライン:
    1. **`trigger_parameter_sync_step>1`, `staleness_threshold=0`**
    2. 同期ストリーミングトレーニングが実行されます。Rollouter は一度に `require_batches*ppo_mini_batch_size*trigger_parameter_sync_step` 個のサンプルを生成し、Trainer は `require_batches*ppo_mini_batch_size` 個のサンプルをフェッチするたびにローカルトレーニングを実行し、`trigger_parameter_sync_step` 回トレーニングした後、Trainer と Rollouter はパラメータ同期を実行します。
    3. a と比較して、一度により多くのサンプルが生成されるため、リソースのアイドル状態が少なくなります。
    4. 1 ステップのトレーニングでは、最初のバッチのサンプルをフェッチするのを待つときと、最後のパラメータ更新中にトレーニング完了を待つときの、2 つのリソースアイドル期間が発生します。
    5. 図 b のように動作します。

3. 古いサンプルを使用した非同期ストリームパイプライン:
    1. **`trigger_parameter_sync_step>=1`, `staleness_threshold>0`, `partial_rollout=False`**
    2. パラメータ更新後、Rollouter は最大で `rollout_num` 個のサンプルを生成するように計画します（実際には、ロールアウト速度によって生成サンプル数がこの値より少なくなる可能性があります）。
    3. ロールアウトプロセスが比較的速い場合、Rollouter はパラメータ同期の直後に Trainer がすぐに使用できるように、いくつかの追加サンプル `num_stale_samples` を生成します。
       パラメータ同期をトリガーする場合、Rollouter に進行中のタスクがある場合、タスクの完了を待ってから新しいタスクを追加しません。
    4. b と比較して、最初のステップのトレーニングを除き、後続のトレーニングでは最初のバッチのロールアウト完了を待つ時間はなくなりますが、アクティブなタスクの完了を待つ時間は発生する可能性があります。
    5. 図 c のように動作します。

4. 部分的ロールアウトを使用した非同期ストリームパイプライン:
    1. **`trigger_parameter_sync_step>=1`, `staleness_threshold>0`, `partial_rollout=True`**
    2. c と比較して、パラメータ同期をトリガーする場合、Rollouter にサンプル生成中のタスクがあれば、Rollouter はロールアウトプロセスを中断し、パラメータ同期を実行します。中断されたサンプルは、同期後に生成が継続されます。これにより、アクティブなタスクの完了を待つ時間が短縮されます。
    3. 図 d のように動作します。

![fully_async_policy_mode](
https://github.com/ArronHZG/verl-community/blob/recipe/async_policy/docs/fully_async_policy_mode.svg?raw=true)

### 主要メトリクス

| メトリクス | 意味 |
|------------------------------------------------|--------------------------------------------------------------------------------------------------------|
| `trainer/idle_ratio`                           | Trainer のアイドル率 |
| `rollouter/idle_ratio`                         | Rollouter のアイドル率 |
| `fully_async/count/stale_samples_processed`    | トレーニングで使用された古いサンプル総数 |
| `fully_async/count/stale_trajectory_processed` | トレーニングで使用された古い軌跡（trajectory）総数（1 サンプルが `rollout.n` 個の軌跡を生成） |
| `fully_async/partial/total_partial_num`        | 2 回の `trigger_parameter_sync_step` の間に Trainer が処理した部分サンプルの数 |
| `fully_async/partial/partial_ratio`            | 2 回の `trigger_parameter_sync_step` の間に Trainer が処理した部分サンプルの割合 |
| `fully_async/partial/max_partial_span`         | 2 回の `trigger_parameter_sync_step` の間に Trainer が処理した部分サンプルの最大パラメータスパン |

### パラメータ調整推奨事項

* リソース割り当てと調整:
    * 適切なリソース割り当ては、優れたトレーニング効率を達成するための前提条件です。理想的なリソース割り当ては、ロールアウト時間とトレーニング時間を近づけることで、トレーニングプロセス全体のパイプラインバブルを最小限に抑え、リソースのアイドル状態を防ぎ、Trainer が古いサンプルを使用しないようにする必要があります。実際のトレーニングシナリオでは、実際のトレーニング中のロールアウトとトレーニングのアイドル時間（`rollouter/idle_ratio` および `trainer/idle_ratio` から取得可能）に基づいてリソース割り当てを調整できます。`rollouter/idle_ratio` が高く `trainer/idle_ratio` が低い場合は、Trainer のリソースを増やし、Rollouter のリソースを減らすべきであり、その逆も同様です。

* 主要パラメータ:
    * `staleness_threshold`: 高すぎると、より多くの古いサンプルが使用され、モデルのパフォーマンスに影響します。1 未満に設定することを推奨します。
    * `require_batches`: 1 に近いほど、純粋なストリーミングプロセスに近くなり、トレーニングバブルが小さくなり、速度面での加速効果が大きくなりますが、サンプルの処理順序に影響します。
    * `trigger_parameter_sync_step`: 設定が小さいほど、オンポリシーに近くなりますが、頻繁なパラメータ同期を引き起こします。ロングテールサンプルは、短いサンプルでは埋められないリソースの無駄を引き起こし、リソース利用率が低下します。設定が大きいほど計算効率は高くなりますが、オフポリシーの影響を受けるため精度に影響します。
    * `rollout.test_freq`: これには Rollouter のリソースが占有されるため、小さく設定しすぎないことを推奨します。

* モード選択: 異なるパラメータを調整することで、Fully Async アーキテクチャは異なるレベルの最適化加速をサポートし、さまざまなシナリオのタスクに適しています。
    * トレーニングの安定性とオンポリシー性を確保する必要があり、速度要件が低い小規模タスクについては、オンポリシーパイプラインモード（モード 1）を試すことができます。
    * トレーニングスループットの向上は必要だが、鮮度（staleness）に敏感なシナリオについては、ストリームオフポリシーパイプラインモードを試すことができます。つまり、`trigger_parameter_sync_step>1` を設定してトレーニング効率を向上させますが、同期メカニズム（`staleness_threshold=0`）は維持します（モード 2）。
    * トレーニング速度要件が高く、ある程度のオフポリシーと鮮度を許容できる大規模タスクについては、`staleness_threshold>0` および `partial_rollout=True` を設定して、非同期ストリームパイプラインモード（モード 3 または 4）を使用してトレーニング効率を向上させることができます。

### クイックスタート

```shell
rollout_mode="async"
rollout_name="vllm" # sglang または vllm
if [ "$rollout_mode" = "async" ]; then
    export VLLM_USE_V1=1
    return_raw_chat="True"
fi

train_prompt_bsz=0
gen_prompt_bsz=1
n_resp_per_prompt=16
train_prompt_mini_bsz=32
total_rollout_steps=$(((512*400)))
test_freq=10
staleness_threshold=0
trigger_parameter_sync_step=16
partial_rollout=False


python -m recipe.fully_async_policy.fully_async_main \
	train_batch_size=${train_prompt_bsz} \
    data.gen_batch_size=${gen_prompt_bsz} \
    data.return_raw_chat=${return_raw_chat} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.actor.strategy=fsdp2 \
    critic.strategy=fsdp2 \
    actor_rollout_ref.hybrid_engine=False \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.name=${rollout_name} \
    actor_rollout_ref.rollout.mode=${rollout_mode} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    trainer.nnodes="${NNODES_TRAIN}" \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    rollout.nnodes="${NNODES_ROLLOUT}" \
    rollout.n_gpus_per_node="${NGPUS_PER_NODE}" \
    rollout.total_rollout_steps="${total_rollout_steps}" \
    rollout.test_freq="${test_freq}" \
    async_training.staleness_threshold="${staleness_threshold}" \
    async_training.trigger_parameter_sync_step="${trigger_parameter_sync_step}" \
    async_training.partial_rollout="${partial_rollout}"
```

## 実験

### 7B モデルでの非同期トレーニング

Qwen2.5-Math-7B を使用して、長い候補と複数のリソース下での完全非同期戦略の利点を検証しました。`async stream pipeline with stale samples` (古いサンプルあり非同期ストリームパイプライン) 戦略を使用し、実験結果に大きな影響を与えることなく、32枚、64枚、128枚のカードで約 2 倍のパフォーマンス向上を達成しました。

*   マシン: H20
*   モデル: Qwen2.5-Math-7B
*   ロールアウト長: `max_response_length` FSDP2: 28K トークン;
*   アルゴリズム: DAPO
*   データセット: TRAIN\_FILE: dapo-math-17k.parquet TEST\_FILE: aime-2024.parquet
*   エンジン: vllm+FSDP2
*   `rollout.n`: 16
*   `ppo_mini_batch_size`: 32
*   `test_freq`: 20

*   コロケート同期:
    *   step: 400
    *   `train_batch_size`: 512

*   `fully_async_policy`:
    *   `total_rollout_steps`: 512*400
    *   `require_batches`: 4
    *   `trigger_parameter_sync_step`: 4
    *   `staleness_threshold`: 0.5
    *   `partial_rollout`: True

| トレーニングモード | リソース割り当て | step | gen | old\_log\_prob | update\_actor | 100 stepあたりの合計時間 | 200 stepあたりの合計時間 | 300 stepあたりの合計時間 | 400 stepあたりの合計時間 | acc/mean@1 |
|:--------------------:|:---------------------:|:--------:|:--------:|:--------------:|:--------------:|:------------------------:|:------------------------:|:------------------------:|:------------------------:|:-------------------------------:|
| コロケート同期 | 32 | 790.10 | 357.41 | 107.71 | 313.81 | 13時間 44分 | 1日 3時間 43分 | 2日 9時間 22分 | 3日 17時間 5分 | max: 0.3313<br>last: 0.2448 |
| fully\_async\_policy | 16:16 | 294.77 | 21.26 | \ | 269.80 | 7時間 58分<br>(1.72x) | 16時間 21分<br>(1.70x) | 1日 0時間 53分<br>(2.31x) | 1日 9時間 26分<br>(2.66x) | max: 0.3302<br>last: 0.2333 |
| コロケート同期 | 64 | 365.28 | 150.72 | 70.26 | 133.41 | 10時間 22分 | 20時間 45分 | 1日 7時間 6分 | 1日 17時間 32分 | max: 0.3365<br>last: 0.2333 |
| fully\_async\_policy | 32:32 | 189.26 | 28.46 | \ | 156.98 | 4時間 57分<br>(2.09x) | 10時間 14分<br>(2.03x) | 16時間 58分<br>(1.83x) | 21時間 40分<br>(1.92x) | max: 0.3677<br>last: 0.3406 |
| コロケート同期 | 128 | 356.30 | 177.85 | 53.92 | 113.81 | 8時間 36分 | 17時間 56分 | 1日 5時間 6分 | 1日 16時間 48分 | max: 0.3573<br>last: 0.2958 |
| fully\_async\_policy | 64:64 | 150.63 | 33.14 | \ | 113.16 | 3時間 13分<br>(2.67x) | 6時間 46分<br>(2.65x) | 10時間 53分<br>(2.67x) | 17時間 22分<br>(2.35x) | max: 0.3521<br>last: 0.3094 |

> ソースデータ: https://wandb.ai/hou-zg-meituan/fully-async-policy-colocate_async?nw=nwuserhouzg

### 128カード 7B 非同期モード実験

Qwen2.5-Math-7B を使用して、fully async がサポートする各種モードの影響を検証しました。ストリーミングによるメリットは約 1.6 倍であり、鮮度と部分的ロールアウトを組み合わせることで、メリットは 2.35 倍に達することがわかります。

| モード | step | gen | old\_log\_prob | update\_actor | 100 stepあたりの合計時間 | 200 stepあたりの合計時間 | 300 stepあたりの合計時間 | 400 stepあたりの合計時間 | acc/mean@1 |
|:-------------------------------------------------------------------------------------------------------:|:--------:|:--------:|:--------------:|:--------------:|:------------------------:|:------------------------:|:------------------------:|:------------------------:|:------------------------------:|
| コロケート同期 | 356.30 | 177.85 | 53.92 | 113.81 | 8時間 36分 | 17時間 56分 | 1日 5時間 6分 | 1日 16時間 48分 | max: 0.3573<br>last: 0.2958 |
| ストリームオフポリシーパイプライン<br>(+fully async: trigger\_parameter\_sync\_step= 4,<br>require\_batches= 4) | 231.34 | 128.47 | \ | 98.77 | 4時間 25分 | 9時間 41分 | 15時間 2分 | 1日 1時間 53分 | max: 0.2844<br>last: 0.2604 |
| 古いサンプルあり非同期ストリームパイプライン<br>(+staleness\_threshold=0.5) | | | | | | | | | |
| 部分的ロールアウトあり非同期ストリームパイプライン<br>(+partial\_rollout=True) | 150.63 | 33.14 | \ | 113.16 | 3時間 13分 | 6時間 46分 | 10時間 53分 | 17時間 22分 | max: 0.3521<br>last: 0.3094 |

> ソースデータ: https://wandb.ai/hou-zg-meituan/fully-async-policy-stream_stale_partial?nw=nwuserhouzg

### 128カード 7B 鮮度（Staleness）アブレーション実験

`async stream pipeline with partial rollout` (部分的ロールアウトあり非同期ストリームパイプライン) モードの下で、鮮度設定がトレーニング効率に与える影響を検証しました。
鮮度の値が大きいほど、最終的なメリットが顕著になることがわかりました。
また、`staleness_threshold` が 0.3 と 0.5 の場合の時間が非常に近いことも確認されました。これは、トレーニングステップが増加するにつれて応答長が大きく変化し、トレーニングの不安定性を引き起こすためです。この問題については、さらなる分析と最適化が必要です。

| staleness\_threshold | step | gen | old\_log\_prob | update\_actor | 100 stepあたりの合計時間 | 200 stepあたりの合計時間 | 300 stepあたりの合計時間 | 400 stepあたりの合計時間 | acc/mean@1 |
|:---------------------:|:--------:|:--------:|:--------------:|:--------------:|:------------------------:|:------------------------:|:------------------------:|:------------------------:|:-----------------------------:|
| 0 | 231.34 | 128.47 | \ | 98.77 | 4時間 25分 | 9時間 41分 | 15時間 2分 | 1日 1時間 53分 | max: 0.2844<br>last: 0.2604 |
| 0.1 | 171.30 | 58.17 | \ | 109.12 | 3時間 53分 | 8時間 37分 | 14時間 25分 | 19時間 59分 | max: 0.3542<br>last: 0.2979 |
| 0.3 | 146.11 | 38.88 | \ | 103.22 | 3時間 18分 | 6時間 49分 | 11時間 40分 | 17時間 20分 | max: 0.3469<br>last: 0.2865 |
| 0.5 | 150.63 | 33.14 | \ | 113.16 | 3時間 13分 | 6時間 46分 | 10時間 53分 | 17時間 22分 | max: 0.3521<br>last: 0.3094 |

> ソースデータ: https://wandb.ai/hou-zg-meituan/fully-async-policy-stream_stale_partial?nw=nwuserhouzg

### 128カード 7B require\_batches アブレーション実験

複数のテストで、ストリーミング時の一度に発行されるサンプル数が、トレーニング中の応答長に影響を与え、それがトレーニング時間に影響を与えることがわかりました。`async_training.require_batches` を変更することによる結果への影響を検証しました。

| require\_batches | step | gen | old\_log\_prob | update\_actor | 100 stepあたりの合計時間 | 200 stepあたりの合計時間 | 300 stepあたりの合計時間 | acc/mean@1 |
|:-----------------:|:--------:|:-------:|:--------------:|:--------------:|:------------------------:|:------------------------:|:------------------------:|:-----------------------------:|
| 1 | 203.47 | 30.88 | \ | 181.08 | 3時間 31分 | 8時間 29分 | 17時間 36分 | max: 0.349<br>last: 0.326 |
| 2 | 158.72 | 26.32 | \ | 128.08 | 3時間 35分 | 7時間 38分 | 13時間 57分 | max: 0.351<br>last: 0.3406 |
| 4 | 124.64 | 25.62 | \ | 95.06 | 3時間 13分 | 6時間 46分 | 10時間 53分 | max: 0.3521<br>last: 0.3521 |

> ソースデータ: https://wandb.ai/hou-zg-meituan/fully-async-policy-ablation_require_batches?nw=nwuserhouzg

### 30B モデル モード実験

Qwen3-30B-A3B-Base モデルで、`async stream pipeline with staleness samples` (古いサンプルあり非同期ストリームパイプライン) 戦略を使用し、コロケート設定と比較して 1.7 倍のパフォーマンス向上を達成しました。特筆すべきは、これが非同期によって達成可能なパフォーマンス向上の上限から程遠い点です。第一に、比較実験では最大応答長がわずか 8k しか使用されず、これは以前の実験の 20k シーケンス長よりもはるかに短いため、ロールアウトのテール効果が目立ちませんでした。第二に、Rollout に 96 GPU、Trainer に 32 GPU を使用するという非常に偏ったリソース割り当てを採用しましたが、これは最適な構成ではありません。実験中、現在の verl 実装には、データが GPU 数で均等に割り切れる必要があるなど、いくつかの制約があり、リソース調整の柔軟性が低下していることが観察されました。さらに、非同期トレーニングとデプロイが加速するにつれて、パフォーマンスの差は徐々に縮まっています。そのため、今後の焦点は、より柔軟なリソース割り当てと動的なリソース調整を可能にすることになります。

*   マシン: H20
*   モデル: Qwen3-30B-A3B-Base
*   ロールアウト長: `max_response_length`: 8K トークン;
*   アルゴリズム: GRPO
*   データセット: TRAIN\_FILE: dapo-math-17k.parquet TEST\_FILE: aime-2024.parquet
*   エンジン: vllm+Megatron
*   `rollout.n`: 16
*   `ppo_mini_batch_size`: 128
*   `test_freq`: 20

*   コロケート同期:
    *   step: 400
    *   `train_batch_size`: 512

*   `fully_async_policy`:
    *   `total_rollout_steps`: 512*400
    *   `trigger_parameter_sync_step`: 512/128 = 4
    *   `staleness_threshold`: 0.5
    *   `partial_rollout`: True

| トレーニングモード | リソース割り当て | Step | Gen | Old Log Prob | Ref | Update Actor | 100 Step合計時間 | 200 Step合計時間 | 300 Step合計時間 | 400 Step合計時間 | Acc/Mean@1 |
|----------------------|--------------------|---------|--------|--------------|--------|--------------|---------------------|---------------------|---------------------|---------------------|-----------------------------|
| コロケート同期 | 128 | 497.89 | 348.05 | 28.73 | 20.86 | 86.27 | 13時間 36分 | 1日 3時間 48分 | 1日 19時間 4分 | 2日 11時間 39分 | max: 0.3500<br>last: 0.3208 |
| 完全非同期ポリシー | 96:32 | 282.75 | 22.06 | \ | 50.05 | 206.63 | 6時間 45分 (2.01x) | 14時間 48分 (1.88x) | 1日 0時間 9分 (1.78x) | 1日 10時間 41分 (1.72x) | max: 0.3813<br>last: 0.3448 |

> ソースデータ: https://wandb.ai/hou-zg-meituan/fully-async-policy-30B?nw=nwuserhouzg

## マルチターン・ツール呼び出し

**recipe/retool** および **ToolAgentLoop** を参考にし、`fully_async_policy` の `partial_rollout` をサポートするマルチターン・ツール呼び出しループである **AsyncPartialToolAgentLoop** を実装しました。

### コア設計
`AsyncPartialToolAgentLoop` は `ToolAgentLoop` から継承し、`fully_async_policy` の非同期トレーニングモードに適応されています。`partial_rollout=True` の場合、Rollouter はパラメータを Trainer と同期する前に進行中の生成タスクを中断します。`AsyncPartialToolAgentLoop` は次のことが可能です:
1.  **タスクの中断**: 現在の状態を保存するために、中断シグナルに応答します。現在、割り込みは `GENERATING` プロセス中、または他の状態が完了した後に発生します。
2.  **タスクの再開**: パラメータ同期完了後、最初からではなく保存された状態から実行を再開します。

### 使用方法
`fully_async_policy` でのマルチターン・ツール呼び出しを伴う RL トレーニングは、`recipe/retool` と同様です。これは、設定ファイルで `multi_turn` 構成を指定することで有効になります。
1.  **SFT ステージ**: まず、モデルはツール呼び出し形式の指示に従うことを学習するために SFT を受ける必要があります。
2.  **マルチターン構成**: `fully_async_policy` トレーニング構成で、以下のパラメータを設定します。
    ```yaml
    actor_rollout_ref:
      rollout:
        multi_turn:
          enable: True # fully_async_policy モードでは AsyncPartialToolAgentLoop がデフォルトで使用されます
          # その他の multi_turn 関連の構成
    ```
3.  **Async パラメータ**: 効率を向上させるために、マルチターン・ツール呼び出しを使用する場合は `partial_rollout` および `staleness_threshold` を有効にすることを推奨します。
    ```yaml
    async_training:
      partial_rollout: True
      staleness_threshold: 0.5
      # その他の async パラメータ
    ```
4.  **例**: `recipe/fully_async_policy/shell/dapo_7b_async_retool.sh` を参照してください。

### 実験結果
マルチターン・ツール呼び出しタスクに対する `fully_async_policy` のパフォーマンスを検証するため、標準の `colocate` 同期モードと比較しました。主要なパラメータ設定は以下の通りです。
*   **SFT モデル**: `Qwen2.5-7B-Instruct` をベースとし、`ReTool-SFT` データセットで 6 エポック学習済み
*   **RL アルゴリズム**: DAPO
*   **データセット**:
    *   Train: `DAPO-Math-17k`
    *   Test: `aime_2025`
*   **リソースとモードの比較**:
    *   `colocate sync`: 32 H20 GPU
    *   `fully_async_policy`: Trainer に 16 GPU + Rollouter に 16 GPU
*   **主要構成**:
    1.  **ツール呼び出し構成**:
        *   `multi_turn.enable: True`
        *   `multi_turn.max_user_turns: 16`
        *   `multi_turn.max_assistant_turns: 16`
        *   `multi_turn.tool_config_path: recipe/retool/sandbox_fusion_tool_config.yaml`
    2.  **`colocate sync` 構成**:
        *   `ppo_mini_batch_size: 16`
        *   `train_batch_size: 64`
    3.  **`fully_async_policy` 構成**:
        *   `ppo_mini_batch_size: 16`
        *   `trigger_parameter_sync_step: 4`
        *   `require_batches: 1`
        *   `staleness_threshold: 1`
        *   `partial_rollout: True`

| トレーニングモード | リソース割り当て | step | gen | old\_log\_prob | update\_actor | 100 stepあたりの合計時間 | 200 stepあたりの合計時間 | aime\_2025 acc/mean@30 |
|:------------------: |:-------------------: |:-------:|:-------:|:------------:	|:------------:	|:----------------------:	|:----------------------:	|:---------------------------:|
| コロケート | 32 | 375.47 | 228.03 | 35.19 | 111.84 | 9時間 46分 | 22時間 28分 | start:0.1078<br>last:0.2056 |
| fully\_async\_policy | 16: 16 | 221.36 | 40.59 | \ | 179.58 | 6時間 19分<br>(1.55x) | 14時間 4分<br>(1.60x) | start:0.11<br>last:0.2044 |

> ソースデータ: https://wandb.ai/hou-zg-meituan/fully-async-policy-multiturn-tool?nw=nwuserhouzg

## 今後の予定

*   GRPO 実験
*   Megatron への適応
*   SGLang の統合
*   転送キュー（Transfer queue）の統合
*   非同期パラメータ同期
*   AReaL 非同期アルゴリズムの実装
*   TPPO アルゴリズムの実装
*   マルチターンおよびツールサポート
```