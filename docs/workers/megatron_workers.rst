Megatron-LM バックエンド
=======================

最終更新日: 12/01/2025.

Verl では、actor、critic、reference、rollout、reward モデルのさまざまなワーカーを実装することにより、Megatron Backend をサポートしています。また、`megatron_vllm.py <https://github.com/volcengine/verl/blob/main/verl/workers/sharding_manager/megatron_vllm.py>`_ および `megatron_sglang.py <https://github.com/volcengine/verl/blob/main/verl/workers/sharding_manager/megatron_sglang.py>`_ において、Megatron-LM と vLLM/SGLang を使用した ``3DHybridEngine`` を実装しています。

**長所**

*   最高のスケーラビリティとスループットを実現するため、5D パラレリズム（TP、EP、CP、DP、PP）およびシーケンスパラレリズムをサポートします。
*   3D HybridEngine は、ピークメモリ使用量を大幅に削減し、actor と rollout 間の重み同期オーバーヘッドを低減できます。

**短所**

*   Huggingface モデルと Megatron チェックポイントには、変換のためのツールが必要です。


開発の進捗状況
--------------------

`[Deprecated]` は、その機能が latest バージョンの verl でサポートされていないことを意味します。`[To-Optimize]` は、機能は実装されているものの、まだ最適化されていないことを意味します。`[WIP]` は、現在作業中であることを意味します。`[In-Release]` は、機能が準備完了でレビュープロセスに入っており、間もなく利用可能になることを意味します。


+---------------+-----------------------------------------------------------+
| [Deprecated]  | カスタムモデルを使用した Megatron 3D Parallelism          |
+---------------+-----------------------------------------------------------+
| [Done]        | Megatron 0.11.0 ``GPTModel`` サポート                     |
+---------------+-----------------------------------------------------------+
| [Done]        | Megatron GRPO サポート                                    |
+---------------+-----------------------------------------------------------+
| [Done]        | vLLM 0.8.2 を使用した Megatron、per-tensor weights loading 付き |
+---------------+-----------------------------------------------------------+
| [Done]        | Context Parallel を使用した Megatron                      |
+---------------+-----------------------------------------------------------+
| [Done]        | Qwen2MoE モデルサポート                                     |
+---------------+-----------------------------------------------------------+
| [To-Optimize] | Megatron dist チェックポイント                            |
+---------------+-----------------------------------------------------------+
| [To-Optimize] | Huggingface および Megatron チェックポイントコンバーター  |
+---------------+-----------------------------------------------------------+
| [To-Optimize] | 効率的な融合線形、エントロピー、クロスエントロピー          |
+---------------+-----------------------------------------------------------+
| [Done]        | Megatron オフロード（param、grad、optimizer）             |
+---------------+-----------------------------------------------------------+
| [Done]        | Megatron プロファイラ                                     |
+---------------+-----------------------------------------------------------+
| [In-Release]  | Megatron 0.12.0、vLLM 0.8.3 および Fused Attn 付き TE 2.2 |
+---------------+-----------------------------------------------------------+
| [WIP]         | Moonlight/DeepSeek-V3 モデルサポート                      |
+---------------+-----------------------------------------------------------+
| [WIP]         | Expert Parallel サポート                                  |
+---------------+-----------------------------------------------------------+
| [WIP]         | Megatron による動的バッチサイズサポート                   |
+---------------+-----------------------------------------------------------+
| [To-Do]       | パフォーマンスチューニング                                |
+---------------+-----------------------------------------------------------+
| [MileStone]   | DeepSeek-V3 671B ポストトレーニングで実行可能              |
+---------------+-----------------------------------------------------------+



Megatron ワーカーのユーティリティ
---------------------------------

MegatronWorker
^^^^^^^^^^^^^^

``MegatronWorker`` は、さまざまな Megatron ワーカークラスの基本クラスです。このクラスでは、``get_megatron_global_info`` および ``get_megatron_rank_info`` 関数を使用して、特定の GPU 上で実行されている各 ``Worker`` の 3D パラレルワールドサイズとランクを取得します。これらの情報は、Megatron Backend の転送プロトコルで使用されます。

さまざまなモデルに対応する以下の ``Worker`` クラスは、``WorkerGroup`` を構築するために利用されます。

さまざまな ``Worker`` クラスには、``@register(dispatch_mode=)`` でデコレートされたさまざまな API が実装されています。これらの API は ray ドライバープロセスから呼び出すことができます。データは、関数の ``dispatch_mode`` に従って正しく収集およびディスパッチされます。サポートされている dispatch\_model（すなわち転送プロトコル）は、`decorator.py <https://github.com/volcengine/verl/blob/main/verl/single_controller/base/decorator.py>`_ で確認できます。

ActorRolloutRefWorker
^^^^^^^^^^^^^^^^^^^^^

このクラスは、Actor/Rollout HybridEngine または参照モデルがモデルを初期化し、計算を実行するために実装されます。

Actor/Rollout HybridEngine
''''''''''''''''''''''''''

1. HybridEngine、Actor、および Rollout の初期化 API。

.. code:: python

   @register(dispatch_mode=Dispatch.ONE_TO_ALL)
   def init_model(self):

``ONE_TO_ALL``: ドライバープロセスから ``init_model`` 関数を呼び出すと、各ワーカー（GPU 上）が以下のモデル初期化プロセスを実行します。

HybridEngine、Actor、および Rollout の初期化の詳細は以下のとおりです。

1. ``MegatronPPOActor`` は、モデルが Megatron で構築された場合の単純な PPO 計算ロジック（ログ確率の計算、モデル更新を含む）を実装します。
2. ``vLLMRollout`` は、vLLM を使用した生成をサポートします。vLLM Engine を変更し、SPMD の下で実行されるようにして、Verl の ``WorkerGroup`` 設計に適合させます。

詳細については、`ソースコード <https://github.com/volcengine/verl/blob/main/verl/workers/megatron_workers.py#L63>`_ を参照してください。

.. code:: python

   # actor モデルの構築
   self.actor = MegatronPPOActor(config=self.config.actor,
                                 model_config=self.actor_model_config,
                                 megatron_config=megatron_config,
                                 actor_module=self.actor_module,
                                 actor_optimizer=self.actor_optimizer,
                                 actor_optimizer_config=self.actor_optim_config)

   # rollout の構築
   # rollout の初期化
   rollout = vLLMRollout(actor_module=params,
                        config=self.config.rollout,
                        tokenizer=self.tokenizer,
                        model_hf_config=self.actor_model_config,
                        train_tp=mpu.get_tensor_model_parallel_world_size())
   ...

1. シーケンスの生成とログ確率の再計算

.. code:: python

   @register(dispatch_mode=Dispatch.MEGATRON_PP_AS_DP_PROTO)
   def generate_sequences(self, prompts: DataProto):

- ``Dispatch.MEGATRON_PP_AS\_DP\_PROTO``: actor モデルの PP (Pipeline Parallel) 次元が DP (Data Parallel) 次元として扱われます。その後、ドライバープロセスは、この再編成に従ってデータをディスパッチおよび収集します。これは、HybridEngine において、通常より大きな 3D パラレルサイズが適用される actor の重みが、PP 次元に沿って、かつ TP 次元に沿って収集（ギャザー）されるためです。したがって、対応するデータは、actor モデルではなく、rollout モデルの 3D パラレルグループを経由してディスパッチおよび収集される必要があります。ただし、world\_size および rank 情報は、actor モデルの 3D 情報を記録している ``get_megatron_global_info`` および ``get_megatron_rank_info`` からのみ取得できます。さらに、TP 次元内部でのデータ再シャッフルは、HybridEngine 内で処理されます。

- この関数では、rollout モデルが自己回帰的生成を実行し、actor モデルが生成された応答の古いログ確率を再計算します。

3. actor モデルの更新

.. code:: python

   @register(dispatch_mode=Dispatch.MEGATRON_COMPUTE_PROTO)
   def update_actor(self, data: DataProto):

- ``Dispatch.MEGATRON_COMPUTE\_PROTO``: ユーザーは DP 次元によってパーティション化されたデータを渡します。データは DP グループ内のすべての tp/pp ランクにディスパッチされ、最終的に tp=0 と最後の pp からのみ出力データが収集されます。
- PPO およびエントロピー損失を使用して actor モデルの重みを更新します。


.. note:: 

   現在、トレーニング時の Tensor Parallel Size は、推論時の Tensor Parallel Size と異なる場合があります。


ReferenceModel
''''''''''''''

1. 参照モデルの初期化

参照モデルは、HybridEngine と Optimizer の初期化を行わない点で、actor モデルと同じ関数を使用して初期化されます。その後、actor モデルも ``MegatronPPOActor`` によってラップされます。

2. 参照ログ確率の計算

.. code:: python

   @register(dispatch_mode=Dispatch.MEGATRON_COMPUTE_PROTO)
   def compute_ref_log_prob(self, data: DataProto):

- この関数では、参照モデルが ``MegatronPPOActor`` 内のログ確率計算関数を呼び出して、参照ログ確率を計算します。

CriticWorker および RewardWorker
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. モデルの初期化

参照モデルと非常によく似ています。CriticWorker は、Optimizer の追加の初期化を実行します。

2. CriticWorker の値の計算

.. code:: python

   @register(dispatch_mode=Dispatch.MEGATRON_COMPUTE_PROTO)
   def compute_values(self, data: DataProto):

3. Critic の更新

.. code:: python

   @register(dispatch_mode=Dispatch.MEGATRON_COMPUTE_PROTO)
   def update_critic(self, data: DataProto):

4. 報酬の計算

.. code:: python

   @register(dispatch_mode=Dispatch.MEGATRON_COMPUTE_PROTO)
   def compute_rm_score(self, data: DataProto):


トレーニング最適化ユーティリティ
-------------------------------

Offload
^^^^^^^
リソースが逼迫している場合、オフロード方式を使用することで GPU メモリ使用量を削減でき、トレーニングおよび推論フレームワークが verl の下で適切に動作するのを助けます。これは、パラメータ、勾配、オプティマイザを CPU メモリに移動し、必要になった場合にのみ GPU に戻してロードします。

オフロードを使用したい場合、actor と ref のそれぞれに対して以下のパラメータを追加できます。

.. code:: python

   # actor の場合
   actor_rollout_ref.actor.megatron.param_offload=True \
   actor_rollout_ref.actor.megatron.grad_offload=True \
   actor_rollout_ref.actor.megatron.optimizer_offload=True \
   # ref の場合（grad および optimizer なし）
   actor_rollout_ref.ref.megatron.param_offload=True \


Critic の場合は、これらのパラメータを含めることができます。

.. code:: python

   # critic の場合
   critic.megatron.param_offload=True \
   critic.megatron.grad_offload=True \
   critic.megatron.optimizer_offload=True \


関連する MCore ドキュメント
--------------------------

MCore を使用してさまざまな種類のモデルをトレーニングするための詳細なドキュメントもあります。`MCore Document <https://github.com/volcengine/verl/blob/main/verl/models/mcore/readme.md>`_ を参照してください。