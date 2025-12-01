```rst
=========================================================
HybridFlow プログラミングガイド
=========================================================

最終更新日: 06/02/2025.

.. _vermouth: https://github.com/vermouth1992

著者: `Chi Zhang <https://github.com/vermouth1992>`_

verl は、論文 `HybridFlow <https://arxiv.org/abs/2409.19256v2>`_ [1]_ のオープンソース実装です。本セクションでは、HybridFlow の基本概念、設計の動機、および verl API を使用したプログラミング方法について説明します。

動機と設計
------------------------
我々は、強化学習 (RL) システムをデータフローとして表現します。[4]_。

データフロー
~~~~~~~~~~~~~~~~~~~~

データフローは計算の抽象化です。ニューラルネットワークの学習は典型的なデータフローであり、計算グラフとして表現できます。

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/dataflow.jpeg?raw=true
   :alt: CS231n 2024 講義 4 からのデータフローグラフ

この図 [2]_ は、多項式関数にシグモイド関数が続いた計算グラフを表しています。ニューラルネットワーク計算のデータフローでは、各ノードは演算子 (operator) を表し、各エッジは順伝播/逆伝播の方向を表します。この計算グラフがニューラルネットワークのアーキテクチャを決定します。

RL をデータフローの問題として捉える
++++++++++++++++++++++++++++++++++++++++++++++

強化学習 (RL) の学習もデータフローとして表現できます。以下は、RLHF [3]_ で使用される PPO アルゴリズムを表すデータフローグラフです。

.. image:: https://picx.zhimg.com/70/v2-cb8ab5ee946a105aab6a563e92682ffa_1440w.avis?source=172ae18b&biz_tag=Post
  :alt: PPO データフローグラフ、Zhihu の 低级炼丹师 氏による寄稿

しかし、RL のデータフローは、ニューラルネットワーク学習のデータフローと以下の点で根本的に異なります。

+--------------------------+--------------------------------------------------+---------------------+
| ワークロード                 | ノード                                             | エッジ                |
+--------------------------+--------------------------------------------------+---------------------+
| ニューラルネットワーク学習  | 演算子 (+/-/matmul/softmax)                    | テンソルの移動      |
+--------------------------+--------------------------------------------------+---------------------+
| 強化学習                  | ハイレベル演算子 (rollout/model forward)     | データの移動        |
+--------------------------+--------------------------------------------------+---------------------+

表形式の強化学習の場合、各演算子は単純なスカラー数学演算（例：ベルマン更新）です。深層強化学習 (DRL) では、各演算子はモデル推論/更新のようなハイレベルなニューラルネットワーク計算になります。これにより、RL は二層のデータフロー問題となります。

- 制御フロー (Control flow): ハイレベルな演算子がどのように実行されるかを定義します（例：PPO では、まずロールアウトを実行し、次にアドバンテージ計算を実行し、最後に学習を実行します）。これは **RL アルゴリズムのコアロジック** を表現します。
- 計算フロー (Computation flow): **ニューラルネットワーク計算** のデータフロー（例：モデルの順伝播/逆伝播/オプティマイザ）を定義します。


設計上の選択
~~~~~~~~~~~~~~~~~~~~
LLM 時代以前の DRL で使用されるモデルサイズは通常小さいものでした。そのため、ハイレベルなニューラルネットワーク計算は単一プロセス内で実行可能でした。これにより、計算フローを制御フロー内に単一プロセスとして埋め込むことが可能でした。

しかし、LLM 時代においては、計算フロー（例：ニューラルネットワークの学習）がマルチプロセスプログラムになります。これは自然に 2 つの設計上の選択肢につながります。

1. 制御フローもマルチプロセスプログラムに変換し、計算フローと併置（unified multi-controller）する

- 利点:

  - 固定された計算フローと制御フローの下で **最適なパフォーマンス** を達成します。トレーニングとデータ転送の両方で通信オーバーヘッドが最小限に抑えられるためです。

- 欠点:

  - 計算コードが特定のコントローラコードと結合しているため、ソフトウェアの観点から計算フローや制御フローが **再利用しにくい** です。例えば、PPO のトレーニングループは汎用的なものです。FSDP のような特定の計算フローを用いて PPO トレーニングフローを実装したとします。制御フローと計算フローが結合しているため、計算フローを FSDP から Megatron に切り替えたい場合、制御フローも計算フローも再利用できません。
  - プログラムが柔軟で動的な制御フローを持つ場合、マルチプロセスの性質上、ユーザー側での作業が増えます。

2. フローを分離する: 制御フローには単一プロセス、計算フローにはマルチプロセスを使用する

- 利点:

  - 外部で定義された計算フローを、デカップリング後に **容易に再利用** できます。
  - コントローラは単一プロセスで実行されるため、**異なる制御フロー** を持つ新しい RL アルゴリズムを実装するのは簡単です。

- 欠点:

  - コントローラプロセスと計算プロセスが相互作用するたびに、**追加のデータ通信オーバーヘッド** が発生します。データは双方向に送受信される必要があります。

verl では、後者の戦略である制御フローと計算フローを分離するアプローチを採用しています。verl は、RL アルゴリズムの制御フローと計算エンジンの実装をデカップリングするように設計されています。

全体的な実行図
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

以下は、強化学習ジョブの実行を示す簡略化された図です。この図では、コントローラは単一プロセスで実行され、ジェネレータ/アクターワーカー、クリティックワーカーは複数のプロセスで実行され、特定の रिसースグループに配置されます。ロールアウトのために、コントローラはデータを生成器に渡し、サンプル生成を実行させます。ロールアウトが完了すると、データは次のアルゴリズムステップのためにコントローラに渡されます。他のワーカーに対しても同様の実行が行われます。ハイブリッドコントローラ設計により、データフローと計算がデカップリングされ、計算効率とアルゴリズム学習ループを定義する柔軟性の両方が提供されます。

.. figure:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/driver_worker.png?raw=true
   :alt: 実行図

コードベースのウォークスルー (PPO)
------------------------------------------------

エントリー関数
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
コード: https://github.com/volcengine/verl/blob/main/verl/trainer/main_ppo.py

このファイルでは、上記図に示されるコントローラ (ドライバ) プロセスとして機能するリモート関数 `main_task` を定義します。また、ユーザーがデータセットのデータソースに基づいて報酬関数をカスタマイズできる ``RewardManager`` も定義します。``RewardManager`` は、RL アルゴリズムによって最適化される最終的なトークンレベルの報酬を返す必要があります。ユーザーは、モデルベースの報酬とルールベースの報酬を組み合わせることができます。
``main_task`` は RayPPOTrainer インスタンスを構築し、fit を起動します。``main_task`` は **単一プロセスとして実行される** ことに注意してください。

``main_task`` は Ray クラスターのヘッドノードにスケジュールされないことを強く推奨します。なぜなら、``main_task`` は多くのメモリを消費しますが、ヘッドノードは通常リソースが非常に少ないためです。

Ray トレーナー
~~~~~~~~~~~~~~~~~~~~
コード: https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/ray_trainer.py

RayPPOTrainer は以下を管理します。

- ワーカーおよびワーカーグループの構築
- PPO アルゴリズムのメインループの実行

RayPPOTrainer の fit 関数は **単一プロセスとして実行される** ことに注意してください。

ワーカーおよびワーカーグループの構築
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

各 workerGroup は、リモートで実行されるワーカーのリストを管理します。ワーカーグループは、そのコンストラクタのプロセス内で実行されます。
WorkerGroup 内の各ワーカーは GPU 上で実行されます。ワーカーグループは、コントローラプロセスが特定の計算を実行するために、ワーカーのリストと対話するためのプロキシとして機能します。**これを行うために、ワーカーのメソッドを作業グループのメソッドにバインドし、データのディスパッチとデータ収集を定義する必要があります**。これは、ワーカーの定義セクションで紹介される単純なデコレーションによって行われます。

例えば、PPO では 3 つのワーカーグループを定義します。

- ActorRolloutRef: アクター、ロールアウト、リファレンスポリシーを管理します。ActorRolloutRefWorker は、単一のアクター、単一のロールアウト、単一のリファレンスポリシー、結合されたアクター/ロールアウト、または結合されたアクター/ロールアウト/リフとしてインスタンス化できます。この設計は、さまざまなシナリオで最大限にコードを再利用できるようにすることを目的としています。アクターとロールアウトを併置する理由は、nccl を使用した高速な重み転送のためです。アクターとリファレンスを併置する理由は、リファレンスポリシーが LoRA における PPO のベースモデルであるため、効率的な LoRA PPO を実装するためです。併置は ``verl.single_controller.ray.base.create_colocated_worker_cls`` によって行われ、これらの役割からすべてのクラスメソッドを公開する単一の Ray リモートクラスを作成します。
- Critic: クリティックモデルを管理します。
- Reward: 報酬モデルを管理します。

ワーカーグループは、指定されたリソースプール上で構築されます。リソース पूल は Ray クラスター内の GPU の集合です。

ワーカーの定義
~~~~~~~~~~~~~~~~~~~~

.. _ActorRolloutRefWorker: https://github.com/volcengine/verl/blob/main/verl/workers/fsdp_workers.py

例として `ActorRolloutRefWorker <https://github.com/volcengine/verl/blob/main/verl/workers/fsdp_workers.py>`_ を使用します。
コントローラプロセスに対して公開すべき API は以下の通りです。

- init_model: 基盤となるモデルを構築します
- generate_sequences: プロンプトが与えられたら、応答を生成します
- compute_log_prob: アクターを使用して生成されたシーケンスの対数確率を計算します
- compute_ref_log_prob: リファレンスポリシーを使用して生成されたシーケンスの対数確率を計算します
- save_checkpoint: チェックポイントを保存します

これらのメソッドはワーカー内で定義されており、リモート呼び出しを介してのみ呼び出し可能であることに注意してください。例えば、コントローラプロセスがモデルを初期化したい場合、次のように呼び出す必要があります。

.. code-block:: python

   for worker in actor_rollout_ref_wg:
       worker.init_model.remote()

コントローラプロセスがシーケンスを生成したい場合、次のように呼び出す必要があります。

.. code-block:: python

   data = xxx
   # データを dp チャックに分割
   data_dp_lst = data.split(dp_size)
   output_dp_lst = []
   for i, worker in enumerate(actor_rollout_ref_wg):
       output_future = worker.generate_sequences.remote(data_dp_lst[i])
       output_dp_lst.append(output_future)
   output = torch.cat(ray.get(output_dp_lst), dim=0)

コントローラプロセスがワーカーグループのメソッドを呼び出す場合、一般的に 3 つの部分に分けられます。

- データをデータ並列サイズに分割する
- 対応するデータを各ワーカーにディスパッチする
- 計算が完了したときにデータを収集し、連結する

verl では、この 3 つのプロセスをコントローラプロセスからの単一の呼び出しにカプセル化するための構文糖衣を設計しています。

.. code-block:: python

   @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
   def generate_sequences(data):
       ...

   # ドライバ側
   output = actor_rollout_ref_wg.generate_sequences(data)

ワーカーのメソッドを ``register`` でデコレート (装飾) することで、入力データを各ワーカーにどのように分割およびディスパッチするか、および出力データをコントローラによってどのように収集および連結するかを明示的に定義します。例えば、``Dispatch.DP_COMPUTE_PROTO`` は入力データを dp チャックに分割し、各データを各ワーカーにディスパッチし、出力を収集して結果を連結します。この関数は、ここで定義されている DataProto (https://github.com/volcengine/verl/blob/main/verl/protocol.py) が入力と出力であることを必要とすることに注意してください。


PPO メインループ
~~~~~~~~~~~~~~~~~~~~
上記 API を使用すると、メインループをあたかも単一プロセスプログラムであるかのように実装できます。

.. code-block:: python

   for prompt in dataloader:
       output = actor_rollout_ref_wg.generate_sequences(prompt)
       old_log_prob = actor_rollout_ref_wg.compute_log_prob(output)
       ref_log_prob = actor_rollout_ref_wg.compute_ref_log_prob(output)
       values = critic_wg.compute_values(output)
       rewards = reward_wg.compute_scores(output)
       # compute_advantages は制御プロセス上で直接実行される
       advantages = compute_advantages(values, rewards)
       output = output.union(old_log_prob)
       output = output.union(ref_log_prob)
       output = output.union(values)
       output = output.union(rewards)
       output = output.union(advantages)
       # アクターを更新
       actor_rollout_ref_wg.update_actor(output)
       critic.update_critic(output)

学び (Takeaways)
~~~~~~~~~~~~~~~~~~~~
- このプログラミングパラダイムにより、ユーザーは制御プロセスを変更することなく、異なる計算バックエンドを使用できます。
- このプログラミングパラダイムにより、(WorkerGroup と ResourcePool のマッピングを変更することで) 制御プロセスを変更することなく、柔軟な配置が可能になります。

リポジトリの構成
------------------------------------------------

リポジトリ内の重要なコードファイルは以下のように構成されています。

.. code-block:: bash

   verl # verlパッケージ
     trainer
       main_ppo.py  # RL学習のエントリーポイント
       ppo
         ray_trainer.py  # PPOなどのRLアルゴリズムの学習ループ
       fsdp_sft_trainer.py  # FSDPバックエンドを備えたSFTトレーナー
     config
       generation.yaml  # ロールアウトの構成テンプレート
       ppo_trainer.yaml  # RLトレーナーの構成テンプレート
     workers
       protocol.py  # DataProtoのインターフェース
       fsdp_workers.py   # FSDPワーカーインターフェース: ActorRolloutRefWorker, CriticWorker, RewardModelWorker
       megatron_workers.py  # Megatronワーカーインターフェース: ActorRolloutRefWorker, CriticWorker, RewardModelWorker
       actor
         dp_actor.py  # FSDPバックエンドを持つデータ並列アクター
         megatron_actor.py  # Megatronバックエンドを持つnD並列アクター
       critic
         dp_critic.py  # FSDPバックエンドを持つデータ並列クリティック
         megatron_critic.py  # Megatronバックエンドを持つnD並列クリティック
       reward_model
         megatron
           reward_model.py  # Megatronバックエンドを持つ報酬モデル
       rollout
         vllm
           vllm_rollout.py  # vllmバックエンドを持つロールアウト
         hf_rollout.py  # HuggingFace TGIバックエンドを持つロールアウト
       sharding_manager
         fsdp_ulysses.py  # FSDP + ulysses使用時のデータおよびモデルの再シャーディング
         fsdp_vllm.py  # FSDP + ulysses + vllm使用時のデータおよびモデルの再シャーディング
         megatron_vllm.py  # Megatron + vllm使用時のデータおよびモデルの再シャーディング
     utils
       dataset  # SFT/RM/RL用のデータセット
       reward_score  # 関数ベースの報酬
         gsm8k.py  # gsm8kデータセット用の報酬関数
         math.py  # mathデータセット用の報酬関数
       seqlen_balancing.py  # シーケンス長バランス最適化
     models
       llama  # llama, deepseek, mistralなどのMegatron実装
       transformers  # llama, qwenなどのTransformerモデルに対するulysses統合
       weight_loader_registery.py  # HFチェックポイントをMegatronにロードするためのウェイトローダー登録
     third_party
       vllm  # RLでのvllm使用のためのアダプタ
         vllm_spmd  # vllm >= v0.7アダプタ
   examples  # サンプルスクリプト
   tests  # 統合テストおよび単体テスト
   .github  # 継続的インテグレーションテストの構成


.. [1] HybridFlow: A Flexible and Efficient RLHF Framework: https://arxiv.org/abs/2409.19256v2
.. [2] データフローグラフの出典は CS231n 2024 講義 4: https://cs231n.stanford.edu/slides/2024/lecture_4.pdf
.. [3] PPOデータフローグラフの出典は Zhihu​ の 低级炼丹师: https://zhuanlan.zhihu.com/p/635757674
.. [4] RLFlow
```