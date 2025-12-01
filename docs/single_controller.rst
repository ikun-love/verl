``verl.single_controller`` の設計
==============================================

最終更新日: 2025/05/21

**著者:** `Wang Zhang <https://github.com/zw0610>`__

緒言
-------

このドキュメントは、``verl`` の開発者、特 に ``verl.single_controller`` モジュールの理解やコントリビューションに関心がある方を対象に作成されました。エンドユーザー向けではなく、アーキテクチャ上の論理的根拠と内部の動作原理を理解したいコントリビューターを対象としています。

--------------

起源
------

``single_controller`` モジュールは、デバッグの容易性を維持しつつ、最小限の変更でトイのシングルプロセス RLHF スクリプトを分散システムに適応させるという要請から生まれました。

PyTorch の Distributed Data Parallel (DDP) のような一般的な手法は、通常 ``nn.Module`` をラップし、異なるランクの下で同じ関数を実行する複数のプロセスを起動します。しかし、このアプローチは、分散 RLHF の文脈において次の 2 つの主な制約を提示します。- PPO で要求される複数の DAG (有向非巡回グラフ) の表現が困難であること。- トレーニング中に中間テンソルを検査するのが困難であること。

デバッグ可能性を維持するために、我々はトレーニングループを ``generate_sequences`` や ``compute_advantages`` のように明確に定義されたステージに分割するという異なるアプローチを採用しました。

``verl`` の初期バックエンドとして `Ray <https://www.ray.io/>`__ を選択したのは、Python のクラスメソッドを RPC エンドポイントとして公開できる能力があったためです。しかし、Ray のデフォルトモデルは **1 つのメソッド呼び出しにつき 1 つの RPC** しかサポートしていません。一方、LLM のトレーニングでは通常、複数のプロセス間での調整が必要です。

ユーザーに対して、単一メソッドのための複数 Ray アクターの呼び出しを隠蔽するために、以下のコンポーネントを導入しました。

-  ``WorkerGroup`` – リモートワーカーのグループを管理し、マルチプロセス分散計算に対して統一されたインターフェースを提供します。
-  ``ResourcePool`` – 計算リソースをワーカープロセスにバインドします。
-  ``ClassWithArgs`` – 指定された初期化引数を持つリモートインスタンス化を遅延させます。

--------------

実行例: ``generate_sequences``
-----------------------------------------

設計を説明するために、分散ワーカー全体で ``ActorRolloutRefWorker`` クラスの ``generate_sequences`` メソッドがどのように登録され、呼び出されるかを説明します。

--------------

ステップ 1: デコレータによる登録
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

最初のステップは、ドライバー スクリプトから呼び出されるため、``generate_sequences`` を定義し、``@register`` でデコレートすることです。

**ソース:**
`fsdp_workers.py <https://github.com/volcengine/verl/blob/c59ab2f4788f9a910836a9f2f53dcdb62dfa314e/verl/workers/fsdp_workers.py#L528>`__

.. code:: python

   class ActorRolloutRefWorker(Worker):
       ...
       @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
       def generate_sequences(self, prompts: DataProto):
           prompts = prompts.to(torch.cuda.current_device())
           ...

``@register`` デコレータは、``generate_sequences`` メソッドにメタデータを追加します。現在、機能は変更されませんが、マジックキー (``MAGIC_ATTR``) を介して属性がアタッチされます。

**ソース:**
`decorator.py <https://github.com/volcengine/verl/blob/c59ab2f4788f9a910836a9f2f53dcdb62dfa314e/verl/single_controller/base/decorator.py#L411>`__

.. code:: python

   def register(dispatch_mode=Dispatch.ALL_TO_ALL, execute_mode=Execute.ALL, blocking=True, materialize_futures=True):
       ...
       def decorator(func):
           @wraps(func)
           def inner(*args, **kwargs):
               if materialize_futures:
                   args, kwargs = _materialize_futures(*args, **kwargs)
               return func(*args, **kwargs)

           attrs = {"dispatch_mode": dispatch_mode, "execute_mode": execute_mode, "blocking": blocking}
           setattr(inner, MAGIC_ATTR, attrs)
           return inner

       return decorator

コードが示すように、``dispatch_mode``、``execute_mode``、および ``blocking`` の値が ``generate_sequences`` メソッドにアタッチされます。

--------------

ステップ 2: 初期化時のバインド
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

これらのアタッチされた属性は、``ActorRolloutRefWorker`` が ``RayClassWithArgs`` でラップされて ``RayWorkerGroup`` に渡されるときに抽出され、利用されます。

**ソース:**
`main_generation.py <https://github.com/volcengine/verl/blob/4ae9a0fdab229f75f080e9478807783ed4c97154/verl/trainer/main_generation.py#L82>`__

.. code:: python

   ray_cls_with_init = RayClassWithInitArgs(cls=ray.remote(ActorRolloutRefWorker), config=config, role="rollout")
   resource_pool = RayResourcePool(process_on_nodes=[config.trainer.n_gpus_per_node] * config.trainer.nnodes)
   wg = RayWorkerGroup(resource_pool=resource_pool, ray_cls_with_init=ray_cls_with_init)

``RayWorkerGroup`` の
`初期化 <https://github.com/volcengine/verl/blob/c59ab2f4788f9a910836a9f2f53dcdb62dfa314e/verl/single_controller/ray/base.py#L184>`__
中に、2 つの主要なステップが発生します。

1. ワーカーインスタンス (Ray アクター) が作成されます。
   `RayWorkerGroup._init_with_resource_pool <https://github.com/volcengine/verl/blob/c59ab2f4788f9a910836a9f2f53dcdb62dfa314e/verl/single_controller/ray/base.py#L211>`__
2. ``@register`` でデコレートされたメソッドが ``RayWorkerGroup`` にバインドされます。
   `RayWorkerGroup._bind_worker_method <https://github.com/volcengine/verl/blob/c59ab2f4788f9a910836a9f2f53dcdb62dfa314e/verl/single_controller/ray/base.py#L214>`__

.. figure:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/worker_group_init.png?raw=true
   :alt: initialization_and_binding_of_worker_group

   initialization_and_binding_of_worker_group

このバインド手順が ``verl.single_controller`` の核心です。

**キー関数:**
`WorkerGroup._bind_worker_method <https://github.com/volcengine/verl/blob/c59ab2f4788f9a910836a9f2f53dcdb62dfa314e/verl/single_controller/base/worker_group.py#L143>`__

.. code:: python

   def _bind_worker_method(self, user_defined_cls, func_generator):
       ...
       for method_name in dir(user_defined_cls):
           try:
               method = getattr(user_defined_cls, method_name)
               assert callable(method)
           except Exception:
               continue  # Skip properties
           <<<to be continue 1>>>

メソッドが ``MAGIC_ATTR`` を持つ場合、``@register`` によって設定された属性が抽出されます。

.. code:: python

           <<<continue 1>>>
           if hasattr(method, MAGIC_ATTR):
               attribute = getattr(method, MAGIC_ATTR)
               dispatch_mode = attribute["dispatch_mode"]
               execute_mode = attribute["execute_mode"]
               blocking = attribute["blocking"]

               <<<to be continue 2>>>

上記のフローチャートが示すように、これらの属性は ``func_generator`` に渡されます。しかし、``func_generator`` は ``method_name``、``dispatch_fn``、``collect_fn``、``execute_fn``、``blocking`` を受け取ります。ここで、``dispatch_mode`` (``DP_COMPUTE_PROTO``) に関連付けられた対応する ``dispatch_fn`` と ``collect_fn`` を、`DISPATCH_MODE_FN_REGISTRY <https://github.com/volcengine/verl/blob/c59ab2f4788f9a910836a9f2f53dcdb62dfa314e/verl/single_controller/base/decorator.py#L387>`__ から見つける必要があります。

.. code:: python3

   DISPATCH_MODE_FN_REGISTRY = {
       Dispatch.ONE_TO_ALL: {
           "dispatch_fn": dispatch_one_to_all,
           "collect_fn": collect_all_to_all,
       },
       ...
       Dispatch.DP_COMPUTE_PROTO: {
           "dispatch_fn": dispatch_dp_compute_data_proto,
           "collect_fn": collect_dp_compute_data_proto,
       },
       ...
   }

同様に、``execute_fn`` は ``execute_mode`` によって選択され、次のように抽出されます。

.. code:: python

               <<<continue 2>>>
               # get execute_fn_name
               execute_mode = get_predefined_execute_fn(execute_mode=execute_mode)
               wg_execute_fn_name = execute_mode["execute_fn_name"]

               # get execute_fn from string
               try:
                   execute_fn = getattr(self, wg_execute_fn_name)
                   assert callable(execute_fn), "execute_fn must be callable"
               except Exception:
                   print(f"execute_fn {wg_execute_fn_name} is invalid")
                   raise
               <<<to be continue 3>>>

この ``generate_sequences`` のケースでは: -
``dispatch_mode = Dispatch.DP_COMPUTE_PROTO`` -
``dispatch_fn = dispatch_dp_compute_data_proto`` -
``collect_fn = collect_dp_compute_data_proto`` -
``execute_fn = RayWorkerGroup.execute_all``

ONE_TO_ALL 対 DP_COMPUTE_PROTO
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``dispatch_mode`` は ``dispatch_fn`` と ``collect_fn`` に関連付けられています。名前が示すように、``dispatch_fn`` は ``WorkerGroup`` での入力引数を処理し、入力引数のバッチ (リスト) を生成します。このバッチの各要素は、``WorkerGroup`` にアタッチされたワーカーに供給されます。

``ONE_TO_ALL`` の ``dispatch_fn`` は
`dispatch_one_to_all <https://github.com/volcengine/verl/blob/c59ab2f4788f9a910836a9f2f53dcdb62dfa314e/verl/single_controller/base/decorator.py#L119>`__
であり、これは単にすべての入力引数を、``worker_group`` にアタッチされているワーカーの数 N に等しい N 個のレプリカに複製します。

.. code:: python

   def dispatch_one_to_all(worker_group, *args, **kwargs):
       args = tuple([arg] * worker_group.world_size for arg in args)
       kwargs = {k: [v] * worker_group.world_size for k, v in kwargs.items()}
       return args, kwargs

``DP_COMPUTE_PROTO`` の ``dispatch_fn`` は
`dispatch_dp_compute_data_proto <https://github.com/volcengine/verl/blob/c59ab2f4788f9a910836a9f2f53dcdb62dfa314e/verl/single_controller/base/decorator.py#L350>`__
であり、大きな ``DataProto`` を ``DataProto.chunk`` を使用して N 個の小さな ``DataProto`` に分割します。N は ``worker_group`` の world\_size (ワーカー数) に等しくなります。

.. code:: python

   def dispatch_dp_compute_data_proto(worker_group, *args, **kwargs):
       from verl.single_controller.base.worker_group import WorkerGroup

       assert isinstance(worker_group, WorkerGroup)
       # Note: enable auto padding for dp compute DatapProto
       splitted_args, splitted_kwargs = _split_args_kwargs_data_proto_with_auto_padding(
           worker_group.world_size,
           *args,
           **kwargs,
       )
       return splitted_args, splitted_kwargs

``collect_fn`` は同じパターンに従い、すべてのワーカーからの戻り値のバッチ (リスト) を処理し、それを ``collect_all_to_all`` が行うようにリストにマージするか、``collect_dp_compute_data_proto`` が行うように大きな ``DataProto`` にマージします。

最後に、``func_generator`` を使用して新しいメソッドが動的に生成され、``WorkerGroup`` インスタンスに追加されます。

.. code:: python

               <<<continue 3>>>
               # bind a new method to the RayWorkerGroup
               func = func_generator(
                   self,
                   method_name,
                   dispatch_fn=dispatch_fn,
                   collect_fn=collect_fn,
                   execute_fn=execute_fn,
                   blocking=blocking,
               )

               try:
                   setattr(self, method_name, func)
                   method_names.append(method_name)
               except Exception as e:
                   raise ValueError(f"Fail to set method_name {method_name}") from e

これにより、メソッドが ``WorkerGroup`` インターフェースを介して呼び出し可能になります。

--------------

ステップ 3: 呼び出しチェーン
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

上記のすべてのメカニズムにより、分散呼び出しがシングルプロセスの場合と同一であるかのように感じられます。元のシングルプロセス スクリプトでのコードは次のようになります。

.. code:: python

   rollout = Rollout()
   rollout.generate_sequences(batch)

``verl`` を使用すると、マルチプロセス プログラムは次のようになります。

.. code:: python

   rollout = RayWorkerGroup(resource_pool=[4], RayClassWithArgs(Rollout))
   rollout.generate_sequences(batch)

.. figure:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/call_generate_sequences.png?raw=true
   :alt: call_chain_of_generate_sequences

   call_chain_of_generate_sequences

この単純な呼び出しの背後で: - ``dispatch_fn`` は入力をワーカー全体に分割します - ``execute_fn`` は実際のリモート呼び出しを実行します - ``collect_fn`` は結果を収集します

これらすべてが抽象化されており、開発者は既存のロジックに対する変更を最小限に抑えて分散コードを記述できます。

--------------

RL 後処理トレーニングを超えて: ``verl.single_controller`` の一般化
----------------------------------------------------------------

``verl.single_controller`` モジュールは、強化学習を超えてうまく一般化されます。リモートメソッド呼び出しをバッチ処理するためのクリーンな抽象化を提供し、入力/出力処理を自動化します。

シングルプロセス スクリプトとマルチプロセス スクリプト間のギャップを最小限に抑えることで、``verl.single_controller`` は、RL 後処理トレーニングに限定されない、より広範なドメインでの分散コンピューティングへの扉を開きます。

この設計がコミュニティからのさらなる例や拡張のインスピレーションとなることを願っています。