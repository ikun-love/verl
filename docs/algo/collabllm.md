# レシピ: CollabLLM

最終更新日: 2025/09/22。

> オープンソースアルゴリズムの実装と実験の実行: [Haiquan Chen](https://github.com/chenhaiq), [Shirley Wu](https://github.com/Wuyxin)

🏠 [ホームページ](https://aka.ms/CollabLLM) | 📝 [論文](https://arxiv.org/pdf/2502.00640) | 🤗 [データセットとモデル](https://huggingface.co/collabllm) | ⭐️ [オリジナル実装](https://github.com/Wuyxin/collabllm)

`verl` は、ICML 2025 の優秀論文である「**CollabLLM: From Passive Responders to Active Collaborators**」のためのレシピを提供します。 [CollabLLM](https://aka.ms/CollabLLM) は、LLM がユーザーとの効果的かつ効率的なマルチターンコラボレーションのために最適化されるようにする、統合されたファインチューニングフレームワークです。

**コアアイデア:** モデルは、自分の応答がユーザーとの効果的な*将来*のコラボレーションをどれだけ促進するかによって報酬が与えられます。

論文著者: [Shirley Wu](https://cs.stanford.edu/~shirwu/), [Michel Galley](https://www.microsoft.com/en-us/research/people/mgalley/), Baolin Peng, Hao Cheng, Gavin Li, Yao Dou, Weixin Cai, [James Zou](https://www.james-zou.com/), [Jure Leskovec](https://cs.stanford.edu/people/jure/), [Jianfeng Gao](https://www.microsoft.com/en-us/research/people/jfgao/)


---
## クイック スタート

### 0. 環境設定
`verl` に必要なパッケージがインストールされていることを確認してください。さらに、`litellm` をインストールし、必要な API キーをエクスポートします。API モデルは、ユーザーシミュレーターおよびオプションで LLM ジャッジ（下記の「Configuration」セクションを参照）に使用されます。

### 1. データセットの準備

まず、提供されているスクリプトを使用してデータセットを処理します（`process_dataset.py` 内の例のコマンドと使用法を参照してください）。

```bash
python process_dataset.py --dataset <> ... --dataset_type <sft or rl>
```


**要件:**
- 入力: Hugging Face のマルチターンデータセット。既存のデータセット: `collabllm/collabllm-multiturn-$DATASET`（ここで `DATASET` は [`math-hard(-large)`, `medium(-large)`, `bigcodebench(-large)`] のいずれかである必要があります）（*-large は CollabLLM 論文で使用されたデータセットです）
- サンプル形式: [collabllm-multiturn-math-hard](https://huggingface.co/datasets/collabllm/collabllm-multiturn-math-hard) を参照してください。
- 独自のデータセットを生成する場合: オリジナルの CollabLLM リポジトリにある [build_dataset.py](https://github.com/Wuyxin/collabllm/blob/main/scripts/engine/build_dataset.py) を使用します。


### 2. モデルのトレーニング

**(オプション) 教師ありファインチューニング (SFT) の場合:**
```bash
bash train_sft_collabllm.sh
```

**強化学習 (RL) の場合:**

```bash
bash train_rl_collabllm.sh
```

RL スクリプトは、`math-hard-large` で CollabLLM をトレーニングする例を示しています。

- 将来の会話をサンプリングするための設定は、`recipe/collabllm/config/collabllm_interaction_config.yaml` にあります。
- マルチターン対応報酬は、次の 3 つの会話レベルの報酬から集計されます。

    ```
    +reward_model.reward_kwargs.metric_weights.accuracy=1 \
    +reward_model.reward_kwargs.metric_weights.interactivity=1 \
    +reward_model.reward_kwargs.metric_weights.token_amount=-0.0001 \
    ```

    タスクに応じて、これらの重みを削除、追加、または変更できます。既に追加可能な実装済みメトリクスのリストは、`recipe/collabllm/metrics` にあります。例えば、`medium-large` では、`accuracy` を `bleu_score` に置き換えることができます。
    ```
    +reward_model.reward_kwargs.metric_weights.bleu_score=1 
    ```
    これにより、代わりにサンプリングされた将来の会話に対して BLEU スコアが適用されます。

## アルゴリズム

| ステップ | 名称 | 説明 |
|------|-------------------------------|-----------------------------------------------------------------------------|
| 1    | モデル応答生成 | モデルはバッチ内の各プロンプトに対して複数の応答を生成します。 |
| 2    | コラボレーションシミュレーション | ユーザーシミュレーター（例: GPT または Claude）が、最大 `max_user_turns` の追加ターンに対して `num_repeat_rollouts` 件の会話をサンプリングします。 |
| 3    | マルチターン対応報酬の計算 | カスタマイズされた会話報酬関数が、サンプリングされた会話に適用されます。報酬が集計され、その後ロールアウト全体で平均化されます。 |
| 4    | モデルの更新 | 計算されたマルチターン対応報酬を使用して、モデルの重みが更新されます。 |

---

## 設定 (Configuration)

主要な設定は、起動スクリプト `train_rl_collabllm.sh` と YAML ファイル `recipe/collabllm/config/collabllm_interaction_config.yaml` によって管理されます。主要な設定セクション:

| セクション | 主要パラメータ / ノート |
|----------------------|-----------------------------------------------------------------------------------------|
| `data` | トレーニング/検証ファイルへのパス、バッチサイズ、シーケンス長。 |
| `actor_rollout_ref` (一般) | ベースモデルパス（アクター + 初期リファレンスに使用）、FSDP 設定、最適化（LR、スケジューラ）。 |
| `actor_rollout_ref` (CollabLLM固有) | `actor_rollout_ref.rollout.multi_turn` の下のハイパーパラメータ: `max_user_turns`、`max_assistant_turns`、`num_repeat_rollouts`。 |
| `interaction` | `collabllm_interaction_config.yaml` で定義されます。ユーザーシミュレーターとハイパーパラメータを指定します。エクスポートされた API キーが必要です。 |
| `reward_model` | デフォルトでは `collabllm` に設定されています。会話報酬と重みを変更するには `reward_model.reward_kwargs.metric_weights` を修正します。LLM ジャッジのハイパーパラメータ（例: `model`、`temperature`）は `reward_model.reward_kwargs.llm_judge_kwargs` の下に配置されます。 |
| `algorithm` | GRPO 固有のハイパーパラメータ（例: `actor_rollout_ref.rollout.n`）。 |
| `trainer` | 分散トレーニング（ノード、ノードごとの GPU）、ロギング (WandB)、チェックポイント作成の頻度。 |

---

## 主要ファイル

| ファイルパス | 目的 |
|-----------|---------|
| `recipe/collabllm/collabllm_agent_loop.py` | `verl/interactions/collabllm_interaction.py` からの `CollabLLMInteraction` を使用して、将来の会話をサンプリングするメインロジック。 |
| `verl/workers/reward_manager/collabllm.py` | `recipe/collabllm/reward_function.py` を活用して各メトリクスを適用することにより、将来の会話に対する報酬を計算します。 |

---

## 謝辞

`verl` コミュニティおよびアドバイザーの皆様からの貢献とご指導に心より感謝申し上げます!