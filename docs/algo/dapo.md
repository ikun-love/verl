# レシピ: Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO)

最終更新日: 2025/06/19.

> オープンソースのアルゴリズム実装と実験実行: [Yuxuan Tong](https://tongyx361.github.io/)、[Guangming Sheng](https://hk.linkedin.com/in/guangming-sheng-b50640211)

🏠 [ホームページ](https://dapo-sia.github.io/) | 📝 [論文@arXiv](https://arxiv.org/abs/2503.14476) | 🤗 [データセットとモデル@HF](https://huggingface.co/collections/BytedTsinghua-SIA/dapo-67d7f1517ee33c8aed059da0) | 🐱 [コード@GitHub](https://github.com/volcengine/verl/tree/recipe/dapo/recipe/dapo) | 🐱 [リポジトリ@GitHub](https://github.com/BytedTsinghua-SIA/DAPO)

> 我々は **D**ecoupled Clip and Dynamic s**A**mpling **P**olicy **O**ptimization (DAPO) アルゴリズムを提案します。本研究を公開することにより、より広範な研究コミュニティと社会に対し、スケーラブルな強化学習への実践的なアクセスを提供し、これらの進歩から誰もが利益を得られるようにします。本システムは、素晴らしい [verl](https://github.com/volcengine/verl) フレームワークに基づいています。彼らの素晴らしい仕事に感謝します！DAPO トレーニングを Qwen2.5-32B ベースモデルに適用したところ、AIME 2024 において、これまでの最先端 (State-of-the-Art) であった DeepSeek-R1-Zero-Qwen-32B よりも優れた性能を示し、学習ステップ数を **50%** 削減しながら **50%** の精度を達成しました。
>
> ![dapo-main-result](https://dapo-sia.github.io/static/images/score.png)

## クイックスタート

1. **Ray クラスター上**でデータセットを準備します。

```bash
bash prepare_dapo_data.sh # デフォルトでは、データセットを ${HOME}/verl/data にダウンロードします
```

2. **任意のマシンから** Ray クラスターにジョブを投入します。

```bash
cd verl # リポジトリのルート
export RAY_ADDRESS="http://${RAY_IP:-localhost}:8265" # 接続する Ray クラスターのアドレス
export WORKING_DIR="${PWD}" # Ray クラスターにパッケージ化するローカルディレクトリ
# yaml ファイルで Ray クラスターの環境変数や pip パッケージなどのランタイム環境を設定します
export RUNTIME_ENV="./recipe/dapo/runtime_env.yaml" # Ray クラスターの環境変数を設定します
bash recipe/dapo/run_dapo_qwen2.5_32b.sh # または他のスクリプト
```

## 再現実行 (Reproduction Runs)

| セットアップ | AIME 2024 正答率 | ハードウェア | イメージ | コミット | 環境変数 | トレーニングスクリプト | トレーニング記録 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| DAPO | 52% | 16x8xH800 | `hiyouga/verl:ngc-th2.6.0-cu126-vllm0.8.3-flashinfer0.2.2-cxx11abi0` | [`4f80e4`](https://github.com/volcengine/verl/tree/4f80e465c2ec79ab9c3c30ec74b9745de61d0490) | [runtime_env.yaml](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/runtime_env.yaml) | [run_dapo_qwen2.5_32b.sh](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/run_dapo_qwen2.5_32b.sh) | [W&B](https://wandb.ai/verl-org/DAPO%20Reproduction%20on%20verl/workspace?nw=wmb4qxfht0n) |
| DAPO w/o Dynamic Sampling | 50% | 16x8xH800 | `hiyouga/verl:ngc-th2.6.0-cu126-vllm0.8.3-flashinfer0.2.2-cxx11abi0` | [`4f80e4`](https://github.com/volcengine/verl/tree/4f80e465c2ec79ab9c3c30ec74b9745de61d0490) | [runtime_env.yaml](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/runtime_env.yaml) | [run_dapo_wo_ds_qwen2.5_32b.sh](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/run_dapo_wo_ds_qwen2.5_32b.sh) | [W&B](https://wandb.ai/verl-org/DAPO%20Reproduction%20on%20verl/workspace?nw=wmb4qxfht0n) |
| DAPO w/o Token-level Loss & Dynamic Sampling | 44% | 16x8xH20 | `hiyouga/verl:ngc-th2.5.1-cu120-vllm0.7.4-hotfix` | [`4f80e4`](https://github.com/volcengine/verl/tree/4f80e465c2ec79ab9c3c30ec74b9745de61d0490) | [runtime_env.yaml](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/runtime_env.yaml) | [run_dapo_early_qwen2.5_32b.sh](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/run_dapo_early_qwen2.5_32b.sh) | [W&B](https://wandb.ai/verl-org/DAPO%20Reproduction%20on%20verl/workspace?nw=wmb4qxfht0n) |

> [!IMPORTANT]
>
> **📢 貢献のお願い！**
>
> 再現実行の結果やセットアップの提出を歓迎します！

## 設定 (Configuration)

### 分離されたクリッピングイプシロン (-> Clip-Higher)

設定例:

```yaml
actor_rollout_ref:
  actor:
    clip_ratio_low: 0.2
    clip_ratio_high: 0.28
```

`clip_ratio_low` および `clip_ratio_high` は、DAPO 目的関数における $\varepsilon_{\text {low }}$ および $\varepsilon_{\text {high }}$ を指定します。

関連するコアコード:

```python
pg_losses1 = -advantages * ratio
pg_losses2 = -advantages * torch.clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)
pg_losses = torch.maximum(pg_losses1, pg_losses2)
```

### ダイナミックサンプリング (グループフィルタリング付き)

設定例:

```yaml
data:
  gen_batch_size: 1536
  train_batch_size: 512
algorithm:
  filter_groups:
    enable: True
    metric: acc # score / seq_reward / seq_final_reward / ...
    max_num_gen_batches: 10 # 負の値を設定すると上限なしを意味します
```

`filter_groups.enable` を `True` に設定すると、出力の `metric` がすべて同じグループ（例: `acc` の場合、すべての出力の精度が 1 または 0 のグループ）がフィルタリングされます。

トレーナーは、`train_batch_size` に十分な適格なグループが得られるか、`max_num_gen_batches` で指定された上限に達するまで、`gen_batch_size` を使用してサンプリングを繰り返します。

関連するコアコード:

```python
prompt_bsz = self.config.data.train_batch_size
if num_prompt_in_batch < prompt_bsz:
    print(f'{num_prompt_in_batch=} < {prompt_bsz=}')
    num_gen_batches += 1
    max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
    if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
        print(f'{num_gen_batches=} < {max_num_gen_batches=}. Keep generating...')
        continue
    else:
        raise ValueError(
            f'{num_gen_batches=} >= {max_num_gen_batches=}. Generated too many. Please check your data.'
        )
else:
    # Align the batch
    traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
    batch = batch[:traj_bsz]
```

### 柔軟な損失集約モード (-> トークンレベル損失)

設定例:

```yaml
actor_rollout_ref:
  actor:
    loss_agg_mode: "token-mean" # / "seq-mean-token-sum" / "seq-mean-token-mean"
    # 注意: "token-mean" がデフォルトの動作です
```

`loss_agg_mode` を `token-mean` に設定すると、ミニバッチ内の全シーケンスの全トークンにわたる（方策勾配）損失を意味します。

関連するコアコード:

```python
if loss_agg_mode == "token-mean":
    loss = verl_F.masked_mean(loss_mat, loss_mask)
elif loss_agg_mode == "seq-mean-token-sum":
    seq_losses = torch.sum(loss_mat * loss_mask, dim=-1)  # token-sum
    loss = torch.mean(seq_losses)  # seq-mean
elif loss_agg_mode == "seq-mean-token-mean":
    seq_losses = torch.sum(loss_mat * loss_mask, dim=-1) / torch.sum(loss_mask, dim=-1)  # token-mean
    loss = torch.mean(seq_losses)  # seq-mean
else:
    raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode}")
```

### 長すぎる応答に対する報酬整形 (Overlong Reward Shaping)

設定例:

```yaml
data:
  max_response_length: 20480 # 16384 + 4096
reward_model:
  overlong_buffer:
    enable: True
    len: 4096
    penalty_factor: 1.0
```

`overlong_buffer.enable` を `True` に設定すると、ハードなコンテキスト制限内であっても長すぎる出力に対してペナルティが課せられます。

具体的には、出力長が `max_response_length - overlong_buffer.len` を超えた分が `0` から `overlong_buffer.len` トークンの範囲にあるとき、ペナルティは線形に `0` から `overlong_buffer.penalty_factor` まで増加します。

関連するコアコード:

```python
if self.overlong_buffer_cfg.enable:
    overlong_buffer_len = self.overlong_buffer_cfg.len
    expected_len = self.max_resp_len - overlong_buffer_len
    exceed_len = valid_response_length - expected_len
    overlong_penalty_factor = self.overlong_buffer_cfg.penalty_factor
    overlong_reward = min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)
    reward += overlong_reward
```

## FAQ

### 論文の「長すぎるフィルタリング (Overlong Filtering)」はどこにありますか？

論文内のほとんどの実験、特に最も性能が高かった実験は、長すぎる出力から適切に学習するという点において「長すぎる報酬整形 (Overlong Reward Shaping)」と重複する部分があるため、Overlong Filtering を適用せずに実行されました。したがって、ここでは実装していません。

### `main` ブランチの [`recipe/dapo` ディレクトリ](https://github.com/volcengine/verl/tree/main/recipe/dapo) と [`recipe/dapo` ブランチ](https://github.com/volcengine/verl/tree/recipe/dapo/recipe/dapo) の違いは何ですか？

[`recipe/dapo` ブランチ](https://github.com/volcengine/verl/tree/recipe/dapo/recipe/dapo) は**そのままの再現**を目的としており、新機能が追加されても更新されません。

`main` ブランチの [`recipe/dapo` ディレクトリ](https://github.com/volcengine/verl/tree/main/recipe/dapo) は、最新の `verl` を拡張してアルゴリズムレシピを実装する方法の例として機能し、新機能とともにメンテナンスされます。

### なぜ変更を加えた後に類似の結果が得られないのですか？

現在の RL インフラストラクチャには依然として本質的な不安定性が残っており、我々もその改善に懸命に取り組んでいます。

一度に**一つのこと**だけを変更することを強く推奨します。

既知の問題をいくつかここに記載します。

1. CUDA グラフの有効化 (`enforce_eager=False`) はモデル性能の低下を引き起こす可能性があり、その原因は現在調査中です。