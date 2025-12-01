# レシピ: 自己対話型ファインチューニング (SPIN)

最終更新日: 2025/05/31

`verl` は、論文「**Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models**」（弱い言語モデルを強力な言語モデルに変換する自己対話型ファインチューニング）(SPIN) に着想を得たレシピを提供します。SPIN は、ゲーム理論に触発された自己対話メカニズムを通じて、反復的な自己改善を可能にする言語モデルのファインチューニングアルゴリズムです。

**核となるアイデア:** モデルは自身と対戦することで学習し、外部の選好（preference）データセットや、より強力な教師モデルへの依存度を減らします。

1.  **合成データ生成:** 現在のモデルが応答を生成し、以前のイテレーションから独自の学習データを生成します。
2.  **二人ゲームの設定:** 単一の LLM によって操作される 2 人のプレイヤーによるゲームです。
3.  **反復的トレーニング:** モデルはポリシーを洗練することで段階的に改善され、各イテレーションのモデルが次のイテレーションの対戦相手となります。

論文著者: [Zixiang Chen](https://github.com/uclaml/SPIN)\*, [Yihe Deng](https://github.com/uclaml/SPIN)\*, [Huizhuo Yuan](https://scholar.google.com/citations?user=8foZzX4AAAAJ)\*, [Kaixuan Ji](https://scholar.google.com/citations?user=FOoKDukAAAAJ), [Quanquan Gu](https://web.cs.ucla.edu/~qgu/)

[[ウェブページ](https://uclaml.github.io/SPIN/)] [[Huggingface](https://huggingface.co/papers/2401.01335)] [[論文](https://arxiv.org/abs/2401.01335)] [[元の実装](https://github.com/uclaml/SPIN)]

verl 実装著者: [Chendong Wang](https://cdwang96.github.io/), [Chenyang Zhao](https://github.com/zhaochenyang20)

---

## 主要機能 (compute_online_dpo_loss) と関連研究
SPIN (Chen et al., 2024) は、言語モデルをファインチューニングするための反復的な自己対話メカニズムを提案しています。各イテレーションにおいて、ロジスティック損失関数を使用する場合の SPIN の学習目的は、Direct Preference Optimization (DPO) 損失 (Rafailov et al., 2023) と等価です。

この `verl` レシピは、DPO 損失を反復的に使用することで (Xu et al., 2023; Xiong et al., 2023; Snorkel AI, 2024)、SPIN の核となる概念を実現します。これは、各イテレーションで、選好（preference）の最適化のために DPO 損失を使用して LLM をファインチューニングすることを意味します。注目すべき点として、Xu et al. (2023) はペアワイズ・クリンジ損失を用いた反復的な選好最適化を探求し、Xiong et al. (2023) は反復学習を用いて KL 制約下での RLHF の理論と実際を結びつける方法について論じています。反復的な選好学習の概念は、オンライン DPO (Guo et al., 2024) でも探求されており、これはオンライン AI フィードバックからの直接的なアライメントに焦点を当てています。オンライン DPO では、学習中に選好データが動的に更新され、モデルが自身の生成データから学習できるようになります。

具体的には、我々は **`compute_online_dpo_loss`** 関数を開発し、これを基盤としてこの SPIN レシピを構築しました。オンライン選好生成を組み込むことにより、このアプローチは固定された外部選好データセットに依存することなく、言語モデルの継続的な改善を可能にします。

**参考文献:**
* [Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models](https://arxiv.org/abs/2401.01335) (Chen et al., 2024)
* [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023)
* [Somethings are more cringe than others: Preference optimization with the pairwise cringe loss](https://arxiv.org/abs/2312.16682) (Xu et al., 2023)
* [Iterative preference learning from human feedback: Bridging theory and practice for rlhf under kl-constraint](https://arxiv.org/abs/2312.11456) (Xiong et al., 2023)
* [Snorkel-Mistral-PairRM-DPO](https://huggingface.co/snorkelai/Snorkel-Mistral-PairRM-DPO) (Snorkel AI, 2024)
* [Direct language model alignment from online ai feedback](https://arxiv.org/abs/2402.04792) (Guo et al., 2024)


## 我々のオンライン DPO 実装

我々の `compute_online_dpo_loss` 関数は、この反復的なオンライン DPO のために、`verl` の既存の PPO インフラストラクチャ（`verl` v0.3.0.post1 に基づく）を適応させます。我々の実装の重要な点は以下の通りです。

* **クリティックなし:** PPO とは異なり、価値関数クリティックを除外します。
* **動的参照モデル:** DPO 損失のために明示的な参照ポリシー (`ref_policy_wg`) が使用されます。この参照モデルの重みは、アクターから定期的に更新されることができ (`ref_update_freq`)、動的なベースラインを提供します。
* **オンライン選好生成:** `compute_onlineDPO_pref` 関数（`core_algos.py` 内）は、報酬源（例：数学の問題に対するルールベースのランキング）に基づいて、選択された (chosen) ペアと拒否された (rejected) ペアを動的に作成します。
* **DPO 損失の統合:** PPO のポリシー損失を、アクターの更新 (`dp_actor.py`) 内で我々の `compute_online_dpo_loss`（`core_algos.py` 内）に置き換え、生成された選好を用いてポリシーを直接最適化します。
* **反復的なトレーニングのオーケストレーション:** `SpinTrainer`（`spin_trainer.py` 内）は、生成、選好ラベリング、オプションの参照モデル更新、およびポリシー更新を含む、ループ全体を管理し、SPIN の原理に沿った継続的な自己改善を可能にします。

---
## アルゴリズム

このレシピは、言語モデルのファインチューニングにおける PPO への代替手段を提供する `verl` 強化学習フレームワークに適応されたオンラインアルゴリズムを実装しています。

**オンラインループ:** PPO のようにスカラー報酬信号を最大化するのではなく、このアプローチは、学習中に *オンライン* で生成された選好データにアライメントするようにポリシーモデルを直接最適化します。

1.  **生成:** 現在のモデルがバッチ内の各プロンプトに対して複数の応答を生成します。
2.  **選好ラベリング:** 関数がこれらの生成された応答を評価し、どちらが選好され（chosen）、どちらが非選好（rejected）であるかを決定します。これは、報酬関数や特定のルールに基づいた暗黙的なランキングによって実行できます。（このレシピでは、数学の問題に対するルールベースのランキングを使用して、より良いものを選択することで実行します）。
3.  **更新:** この選好タプル (`prompt`, `chosen_response`, `rejected_response`) を使用して、参照モデルと比較しながら `compute_online_dpo_loss` によりアクターモデルを更新します。

**SPIN との関連:**
ステップ 2 のオンライン生成ループは、固定されたターゲットデータ分布のみを使用するのではなく、特定の選好ラベリング手法（このレシピでは数学の問題に対するルールベースのランキングによりより良い方を選択）を使用することで、ターゲットデータ分布を動的に変更します。これにより、SPIN の論文のセクション 7 で述べられている「ターゲットデータ分布の動的な変更」の方向性を探求し、固定された人間注釈付きデータの上限を超える LLM 性能の向上を目指します。

---

## 実験の再現 (設定例)

以下の手順は、提供されたテストログに基づき、GSM8K と Qwen2.5-3B-Instruct を使用して SPIN レシピの環境をセットアップし、実行する方法を概説しています。

1.  **環境設定 (Docker の例):**
    ```bash
    # GPU アクセスと共有メモリを備えたコンテナを起動
    docker run -it --name spin_test --gpus all \
        --shm-size=32g \
        --ipc=host \
        -v /path/to/host/.cache:/root/.cache \
        -e HF_TOKEN=<YOUR_HUGGINGFACE_TOKEN> \
        lmsysorg/sglang:latest \
        /bin/bash

    # コンテナ内、またはホストマシンで:
    # /tmp が書き込み可能であることを確認
    mkdir -p /tmp
    chmod 1777 /tmp

    # Python 3.10 (存在しない場合) と venv のインストール
    sudo apt update
    sudo apt install -y python3.10 python3.10-venv tmux
    python3 -m ensurepip --upgrade

    # 仮想環境の作成とアクティベート
    python3 -m venv ~/.python/spin_env
    source ~/.python/spin_env/bin/activate

    # 高速なパッケージインストーラ uv のインストール
    python3 -m pip install uv
    ```

2.  **verl と依存関係のインストール:**
    ```bash
    # verl リポジトリをクローンし、spin ブランチをチェックアウト
    cd ~
    git clone git@github.com:volcengine/verl.git && cd verl

    # flash-attn のインストール (ビルドエラーを処理)
    python3 -m uv pip install wheel packaging
    python3 -m uv pip install flash-attn --no-build-isolation --no-deps

    # sglang 関連の extras を付けて verl をインストール
    python3 -m uv pip install -e ".[sglang]"
    ```
    *注意: `flash-attn` のインストールが失敗した場合は、手動の手順を再試行するか、そのドキュメントを参照してください。*

3.  **ログインとデータ/モデルのダウンロード:**
    ```bash
    # Weights & Biases へのログイン (ロギング用、オプション)
    export WANDB_API_KEY=<YOUR_WANDB_API_KEY>
    # wandb login

    # GSM8K データセットのダウンロード
    python3 examples/data_preprocess/gsm8k.py --local_save_dir ~/data/gsm8k # パスを調整しました

    # ベースモデルのダウンロード (例: Qwen2.5-3B-Instruct)
    huggingface-cli download Qwen/Qwen2.5-3B-Instruct --local-dir $HOME/models/Qwen2.5-3B-Instruct
    ```

4.  **設定:**
    * ダウンロードしたモデル、データへの正しいパス、希望するハイパーパラメータ (`dpo_beta`、学習率など)、および分散トレーニング設定（ノード、ノードごとの GPU 数）を、起動スクリプトで指定された設定ファイル（例: `config/spin_trainer.yaml`）で変更します。
    * `actor_rollout_ref.model`、`data` パス、`reward_model` の設定（使用する場合）、および `trainer.ref_update_freq` に注意してください。

5.  **トレーニングの実行:**
    ```bash
    # CUDA 可視デバイスの設定 (ハードウェアと設定に基づいて調整)
    export CUDA_VISIBLE_DEVICES=0,1,2,3

    # トレーニングスクリプトの起動 (例: test.sh またはカスタムスクリプト)
    # test.sh が正しい設定とメインスクリプトを指していることを確認してください
    bash recipe/spin/run_spin.sh
    ```

---

## 設定

* 主な設定は、通常、起動スクリプトで指定される YAML ファイル（例: `config/spin_trainer.yaml`）を通じて管理されます。
* 主要な設定セクション:
    * `data`: トレーニング/検証プロンプトファイル、バッチサイズ、シーケンス長へのパス。
    * `actor_rollout_ref`: ベースモデル（アクターおよび初期参照用に使用）へのパス、FSDP 設定、最適化パラメータ（学習率、スケジューラ）。
    * `reward_model`: オンライン選好ラベリングに使用される報酬モデルの設定（パス、バッチサイズなど）。よりシンプルな報酬関数を使用する場合は省略可能です。
    * `algorithm`: DPO 固有のハイパーパラメータ（例: `dpo_beta`、`dpo_loss_type`）。
    * `trainer`: 分散トレーニング設定（ノード、ノードごとの GPU 数）、ロギング (WandB)、チェックポイント頻度、および `ref_update_freq`（参照モデルの定期的な更新を有効にする場合は 0 より大きい値に設定）。

---

## 主要ファイル

* `main_spin.py`: Hydra を使用して設定をロードし、`SpinTrainer` を起動するメインのエントリーポイント。
* `spin_trainer.py`: オンライン DPO トレーニングループをオーケストレーションする `SpinTrainer` クラスを定義します。
* `fsdp_workers.py`: FSDP を使用する可能性のある Ray ワーカー（Actor、Reference）を実装します。
* `dp_actor.py`: DPO ポリシー更新ロジックを含むアクタークラスを格納します。
* `core_algos.py`: `compute_online_dpo_loss` および `compute_onlineDPO_pref` のヘルパー関数が含まれます。
* `config/spin_trainer.yaml` (など): レシピのメインの Hydra 設定ファイル。
* `run_spin.sh` (など): トレーニング実行を起動するための Bash スクリプトの例。
* `README.md`: このファイル。

---

## 謝辞

`verl` コミュニティおよびアドバイザー（SPPO から改変）の皆様の貢献と指導に深く感謝いたします。

* [Zixiang Chen](https://sites.google.com/view/zxchen)
* [Yuhao Yang](https://github.com/yhyang201)
* [Yifan Zhang](https://github.com/yifanzhang-pro)
* [Yongan Xiang](https://github.com/BearBiscuit05)
* [Junrong Lin](https://github.com/ocss884)
* [Yuxuan Tong](https://github.com/tongyx361)
* [Guangming Shen](https://github.com/PeterSH6)
* [Biao He](https://www.linkedin.com/in/biao-he/)
* [Qingquan Song](https://qingquansong.github.io/)
* [Chenyang Zhao](https://zhaochenyang20.github.io/Chayenne/)
* [Quanquan Gu](https://web.cs.ucla.edu/~qgu/)