単一コントローラインターフェース
========================================

最終更新日: 05/27/2025 (API docstrings は自動生成されています)。

単一コントローラ（Single Controller）は、Ray やその他のバックエンドを使用して分散ワーカーを管理し、それらに対して関数を実行するための統合されたインターフェースを提供します。これは、とりわけデータ並列処理やモデル並列処理を扱う際に、タスクのディスパッチと結果の収集のプロセスを簡素化します。


コア API
~~~~~~~~~~~~~~~~~

.. autoclass:: verl.single_controller.Worker
   :members: __init__, __new__, get_master_addr_port, get_cuda_visible_devices, world_size, rank

.. autoclass:: verl.single_controller.WorkerGroup
   :members: __init__,  world_size

.. autoclass:: verl.single_controller.ClassWithInitArgs
   :members: __init__, __call__

.. autoclass:: verl.single_controller.ResourcePool
   :members: __init__, world_size, local_world_size_list, local_rank_list

.. autoclass:: verl.single_controller.ray.RayWorkerGroup
   :members: __init__

.. autofunction:: verl.single_controller.ray.create_colocated_worker_cls