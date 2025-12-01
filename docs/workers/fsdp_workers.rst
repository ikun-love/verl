PyTorch FSDP バックエンド
========================

最終更新日: 12/01/2025.

本ドキュメントでは、actor、critic、reference、rollout、および reward モデルのさまざまなワーカーを実装することにより、PyTorch FSDP バックエンドをサポートする方法について説明します。

**利点**

- さまざまなモデルに容易に対応可能。

  - ユーザーは、FSDP と vLLM 間のウェイト同期のために対応する
    ``dtensor_weight_loader`` を実装するだけで済みます。一方、
    ``hf_weight_loader`` については、コード変更なしに、HF と vLLM の両方でサポートされている任意のモデルを直接適用できます。

- 各モデルの順伝播および逆伝播計算を整理しやすい。

**欠点**

- 大規模モデル (例: Llama 70B および 405B) におけるスケーラビリティが低い。
- actor と rollout 間のリシャーディングオーバーヘッドが Megatron-LM
  バックエンドよりも大きくなる可能性がある。

シンプルさから、アルゴリズム研究やプロトタイピングには FSDP
バックエンドの使用を推奨します。

FSDP ワーカー
--------------

ActorRolloutRefWorker
^^^^^^^^^^^^^^^^^^^^^

Actor/Rollout ハイブリッドエンジン
''''''''''''''''''''''''''

1. HybridEngine、Actor、および Rollout の初期化 API。

.. code:: python

   @register(dispatch_mode=Dispatch.ONE_TO_ALL)
   def init_model(self):

``ONE_TO_ALL``: ドライバープロセスから ``init_model`` 関数を呼び出すと、各ワーカー（GPU 上）で以下のモデル初期化プロセスが実行されます。

HybridEngine、Actor、および Rollout の初期化の詳細は以下のとおりです。

1. ``DataParallelPPOActor`` は、モデルが FSDP で構築されている場合の単純な PPO
   計算ロジック（log
   prob の計算、モデルの更新を含む）を実装します。
2. ``vLLMRollout`` は vLLM を使用した生成をサポートします。vLLM
   Engine を変更し、SPMD の下で実行されるようにして、当社の
   ``WorkerGroup`` 設計に適合させます。

詳細については、`ソースコード <https://github.com/volcengine/verl/blob/main/verl/workers/fsdp_workers.py>`_
を参照してください。

1. シーケンスの生成と log prob の再計算

.. code:: python

   @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
   def generate_sequences(self, prompts: DataProto):

- ``Dispatch.DP_COMPUTE_PROTO``: データは DP
  ディメンションに沿ってディスパッチおよび収集されます。

- この関数では、rollout モデルが自己回帰生成を実行し、actor モデルが生成された応答の古い
  log prob を再計算します。

3. actor モデルの更新

.. code:: python

   @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
   def update_actor(self, data: DataProto):

- PPO およびエントロピー損失を使用して actor
  モデルのウェイトを更新します。

ReferenceModel
''''''''''''''

1. Reference モデルの初期化

Reference モデルは、HybridEngine および Optimizer を初期化せずに、actor
モデルと同じ関数を使用して初期化されます。その後、actor モデルも
``DataParallelPPOActor`` によってラップされます。

2. Reference log prob の計算

.. code:: python

   @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
   def compute_ref_log_prob(self, data: DataProto):

- この関数では、reference モデルが ``DataParallelPPOActor``
  内の compute log prob 関数を呼び出して、reference log prob を計算します。

CriticWorker および RewardWorker
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. モデルの初期化

Reference モデルと非常によく似ています。CriticWorker は、Optimizer に対して追加の初期化を実行します。

2. CriticWorker の値の計算

.. code:: python

   @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
   def compute_values(self, data: DataProto):

3. Critic の更新

.. code:: python

   @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
   def update_critic(self, data: DataProto):

4. Reward の計算

.. code:: python

   @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
   def compute_rm_score(self, data: DataProto):


HybridShard
------------

FSDP の `HybridShard` はサポートしていません。これをサポートするには、2D デバイスメッシュを構築し、各モデルに対応する
``dtensor_weight_loader`` および ``hf_weight_loader`` をテストする必要があるかもしれません。