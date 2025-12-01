他の RL(HF) アルゴリズムへの拡張
=================================

最終更新日: 2025/02/25.

PPO アルゴリズムの完全なトレーニングパイプラインは既に実装されています。他のアルゴリズムに拡張するために、ここでは `verl` を使用するための高レベルの原則を分析し、DPO アルゴリズムを実装するためのチュートリアルを提供します。ユーザーは同様のパラダイムに従って、他の RL アルゴリズムに拡張できます。

.. note:: **キーとなる考え方**: 単一のプロセスがマルチプロセスの計算とデータ通信を駆動します。

全体的なアプローチ
----------------

ステップ 1: 各モデル（例: `actor_rollout` モデルにおける ``generate_sequence``、``compute_log_prob``、``update_policy``）に必要なマルチマシン・マルチ GPU の計算が何であるかを検討します。分散型の単一プロセス複数データ (SPMD) 計算を実装し、それらを API にカプセル化します。

ステップ 2: Megatron-LM における FSDP や 3D 並列処理を含むさまざまな分散シナリオに基づいて、マルチプロセス計算間のデータ相互作用の単一プロセス制御を実装します。

ステップ 3: カプセル化された API を活用して制御フローを実装します。

例: オンライン DPO
-------------------

ここでは、`verl` を使用してシンプルなオンライン DPO アルゴリズムを実装します。オンライン DPO のアルゴリズムフローは次のとおりです。

1. アクターモデルと同じ重みを持つプロンプト（ロールアウト）ジェネレーターが存在します。バッチ単位のプロンプトがジェネレーターに供給されると、各プロンプトに対して N 個の応答が生成されます。
2. すべてのプロンプトと応答を検証器（リワードモデルまたはルールベースの関数）に送信してスコアリングします。その後、それらをペアでソートしてトレーニングバッチを形成します。
3. このトレーニングバッチを使用して、DPO を用いてアクターモデルをトレーニングします。このプロセス中、リファレンス ポリシーが必要になります。

ステップ 1: 必要なマルチマシン・マルチ GPU の計算とは
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**サンプルジェネレーター**

実装の詳細:

.. code:: python

   from verl.single_controller.base import Worker
   from verl.single_controller.ray import RayWorkerGroup, RayClassWithInitArgs, RayResourcePool
   import ray

   @ray.remote
   class SampleGenerator(Worker):
       def __init__(self, config):
           super().__init__()
           self.config = config
           
       def generate_sequences(self, data):
           pass

ここで、``SampleGenerator`` は ``torchrun`` によって呼び出されるマルチプロセスと見なすことができ、各プロセスは同じコード (SPMD) を実行します。``SampleGenerator`` は、制御フローが呼び出すための ``generate_sequences`` API を実装する必要があります。内部の実装の詳細では、vllm、sglang、huggingface を含む任意の推論エンジンを使用できます。ユーザーは、`verl/verl/workers/rollout/vllm_rollout/vllm_rollout.py` で実装されているコードを大幅に再利用でき、ここでは詳細には踏み込みません。

**リファレンス ポリシー推論**

API: リファレンスの対数確率を計算します

.. code:: python

   from verl.single_controller.base import Worker
   import ray

   @ray.remote
   class ReferencePolicy(Worker):
       def __init__(self):
           super().__init__()
           self.model = Model()
           
       def infer(self, data):
           return self.model(data)

**アクター更新**

API: アクターモデルのパラメーターを更新します

.. code:: python

   from verl.single_controller.base import Worker
   import ray

   @ray.remote
   class DPOActor(Worker):
       def __init__(self):
           super().__init__()
           self.model = Model()
           self.model = FSDP(self.model)  # または他の分散戦略
           self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
           self.loss_fn = xxx
           
       def update(self, data):
           self.optimizer.zero_grad()
           logits = self.model(data)
           loss = self.loss_fn(logits)
           loss.backward()
           self.optimizer.step()

**注: 制御プロセスと分散計算プロセスを区別する方法**
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- 制御プロセスは、通常 ``@ray.remote`` で直接デコレートされた関数です。
- 計算プロセスは、すべて ``RayWorkerGroup`` でラップされます。

ユーザーは、`verl/verl/trainer/ppo` で実装されている PPO アルゴリズム（FSDP や Megatron-LM バックエンドを含む）で実装されているほとんどの分散計算ロジックを再利用できます。

ステップ 2: さまざまな分散シナリオに基づいて、マルチプロセス間のデータ相互作用の単一プロセス制御を実装します
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**ここで解決すべき核心的な問題は、単一のプロセスがどのようにして複数のプロセスにデータを送信し、マルチプロセスの計算を駆動し、制御プロセスがマルチプロセスの計算結果をどのように取得するかということです。** まず、制御プロセスでマルチプロセスの ``WorkerGroup`` を初期化します。

.. code:: python

   @ray.remote(num_cpus=1)
   def main_task(config):
       # SampleGenerator の構成
       resource_pool = RayResourcePool(process_on_nodes=[8] * 2)  # 16 GPU
       ray_cls = RayClassWithInitArgs(SampleGenerator, config=config)
       # SampleGenerator をリソースプールに配置
       worker_group = RayWorkerGroup(resource_pool, ray_cls)
       
       # リファレンス ポリシーの構成

ご覧のとおり、制御プロセスでは、複数のプロセスが ``RayWorkerGroup`` にラップされています。この ``WorkerGroup`` の内部には ``self._workers`` メンバーがあり、各ワーカーは SampleGenerator の RayActor (https://docs.ray.io/en/latest/ray-core/actors.html) です。`ray_trainer.md` も ``MegatronRayWorkerGroup`` の実装を提供しています。

モデルが FSDP を使用して分散されており、制御プロセスにデータバッチが存在する場合、データ並列処理のために、基盤となる呼び出しプロセスは次のようになります。

.. code:: python

   data = xxx
   data_list = data.chunk(dp_size)

   output = []
   for d in data_list:
       # worker_group._workers[i] は SampleGenerator
       output.append(worker_group._workers[i].generate_sequences.remote(d))

   output = ray.get(output)
   output = torch.cat(output)

単一プロセスが複数のプロセスを呼び出すには、次の 3 つのステップが必要です。

1. 制御プロセスでデータを DP パーツに分割します。
2. データをリモートに送信し、RPC を介してリモート計算を呼び出し、マルチプロセス計算を利用します。
3. 各ワーカーの計算結果を制御プロセスで取得してマージします。

これらの 3 つのステップをコントローラプロセスで頻繁に呼び出すことは、コードの可読性を著しく損ないます。**`verl` では、これらの 3 つのステップを抽象化およびカプセル化しているため、ワーカーのメソッド + 分散 + 収集を ``worker_group`` に登録できます**

.. code:: python

   from verl.single_controller.base.decorator import register

   def dispatch_data(worker_group, data):
       return data.chunk(worker_group.world_size)
       
   def collect_data(worker_group, data):
       return torch.cat(data)

   dispatch_mode = {
       'dispatch_fn': dispatch_data,
       'collect_fn': collect_data
   }

   @register(dispatch_mode=dispatch_mode)
   def generate_sequences(self, data):
       pass

このようにすると、制御プロセス（単一プロセス）上の ``worker_group`` を介してワーカー内部のメソッドを直接呼び出すことができます。

.. code:: python

   output = worker_group.generate_sequences(data)

この一行には、データ分割、データ分散と計算、データ収集が含まれます。

さらに、各モデルのモデル並列処理サイズは、dp、tp、pp を含めて通常固定されています。したがって、これらの一般的な分散シナリオについては、`decorator.py <https://github.com/volcengine/verl/blob/main/verl/single_controller/base/decorator.py>`_ に特定の分散および収集メソッドが事前に実装されており、これらを直接使用して計算をラップできます。

.. code:: python

   from verl.single_controller.base.decorator import register, Dispatch

   @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
   def generate_sequences(self, data: DataProto) -> DataProto:
       pass

ここでは、データインターフェースが ``DataProto`` である必要があります。``DataProto`` の定義は `protocol.py <https://github.com/volcengine/verl/blob/main/verl/protocol.py>`_ にあります。

ステップ 3: メイントレーニングループ
~~~~~~~~~~~~~~~~~~~~~~~~~~

上記のトレーニングフローを使用すると、アルゴリズムの制御フローを実装できます。``main_task`` も ray リモートプロセスであることが推奨されます。

.. code:: python

   @ray.remote(num_cpus=1)
   def main_task(config):
       # SampleGenerator の構成
       resource_pool = RayResourcePool(process_on_nodes=[8] * 2)  # 16 GPU
       ray_cls = RayClassWithInitArgs(SampleGenerator, config=config) 
       # SampleGenerator をリソースプールに配置
       sample_gen = RayWorkerGroup(resource_pool, ray_cls)
       
       # リファレンス ポリシーの構成
       ray_cls = RayClassWithInitArgs(ReferencePolicy)
       ref_policy = RayWorkerGroup(resource_pool, ray_cls)
       
       # アクターの構成
       ray_cls = RayClassWithInitArgs(DPOActor)  
       dpo_policy = RayWorkerGroup(resource_pool, ray_cls)
       
       dataloader = DataLoader()
       
       for data in dataloader:
           # データの生成
           data = sample_gen.generate_sequences(data)
           # 各データに対するスコアの生成
           data = generate_scores(data)
           # ペアワイズデータの生成 (スコアを使用)
           data = generate_pairwise_data(data)
           # ref_log_prob の生成
           data.batch['ref_log_prob'] = ref_policy.infer(data)
           # dpo を使用した更新
           dpo_policy.update(data)
           # ロギング

ここで、異なる ``WorkerGroups`` は、`ray_trainer.py <https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/ray_trainer.py>`_ の場合と同様に、同じリソースプール内、または ``create_colocated_worker_cls`` を使用して異なるリソースプール内に配置できます。