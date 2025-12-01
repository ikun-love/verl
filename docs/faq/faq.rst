Frequently Asked Questions
====================================

最終更新日: 09/24/2025.

Ray 関連
------------

分散 Ray でデバッグするためのブレークポイントを追加するにはどうすればよいですか？
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Ray の公式デバッグガイドを確認してください: https://docs.ray.io/en/latest/ray-observability/ray-distributed-debugger.html


`"Unable to register worker with raylet"`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

この問題の原因は、SLURM がノード上での CPU の共有方法に何らかの制約を追加するなど、システム設定によるものです。
`ray.init()` はマシンの CPU コア数と同じ数のワーカープロセスを起動しようとしますが、SLURM の何らかの制約によって `raylet` プロセスからの `core-workers` の視認性が制限され、問題が発生します。

この問題を解決するには、設定項目 ``ray_init.num_cpus`` をシステムで許可されている数値に設定できます。

分散学習
------------------------

Ray を使用してマルチノードでポストトレーニングを実行するにはどうすればよいですか？
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Ray の公式ガイドに従って、Ray クラスターを起動し、Ray ジョブを投入できます: https://docs.ray.io/en/latest/ray-core/starting-ray.html

その後、設定でジョブに使用するマシンの数に応じて ``trainer.nnode`` 設定を設定します。

Slurm で管理されているクラスターで verl を使用するにはどうすればよいですか？
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Ray は、Slurm 上で Ray クラスターを起動するための `こちらの <https://docs.ray.io/en/latest/cluster/vms/user-guides/community/slurm.html>`_ 公式チュートリアルをユーザーに提供しています。
我々は、以下の手順でマルチノード設定の Slurm クラスター上で :doc:`GSM8K の例 <../examples/gsm8k_example>` を検証しました。

1. [オプション] クラスターが `Apptainer または Singularitys <https://apptainer.org/docs/user/main/>`_ をサポートしており、それを使用したい場合は、verl の Docker イメージを Apptainer イメージに変換します。または、クラスターで利用可能なパッケージマネージャーを使用して環境をセットアップするか、利用可能な他のコンテナランタイム（例: `Slurm's OCI support <https://slurm.schedmd.com/containers.html>`_ を介して）を使用します。

.. code:: bash

    apptainer pull /your/dest/dir/vemlp-th2.4.0-cu124-vllm0.6.3-ray2.10-te1.7-v0.0.3.sif docker://verlai/verl:vemlp-th2.4.0-cu124-vllm0.6.3-ray2.10-te1.7-v0.0.3

2. データセットとモデルチェックポイントを準備するために、:doc:`GSM8K の例 <../examples/gsm8k_example>` に従います。

3. `examples/slurm/ray_on_slurm.slurm <https://github.com/volcengine/verl/blob/main/examples/slurm/ray_on_slurm.slurm>`_ をクラスター固有の情報で変更します。

4. `sbatch` を使用してジョブスクリプトを Slurm クラスターに投入します。

Slurm クラスターの設定は異なる場合があることに注意してください。問題が発生した場合は、一般的な注意点について Ray の `Slurm user guide <https://docs.ray.io/en/latest/cluster/vms/user-guides/community/slurm.html>`_ を参照してください。

Slurm のリソース仕様を変更した場合は、必要に応じてジョブスクリプト内の環境変数を更新してください。


インストール関連
------------------------

`NotImplementedError: TensorDict does not support membership checks with the 'in' keyword.`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

詳細なエラー情報:

.. code:: bash

    NotImplementedError: TensorDict does not support membership checks with the `in` keyword. If you want to check if a particular key is in your TensorDict, please use `key in tensordict.keys()` instead.

問題の原因: linux-arm64 プラットフォームに適したバージョンの tensordict パッケージがありません。確認方法は以下の通りです:

.. code:: bash

    pip install tensordict==0.6.2

出力例:

.. code:: bash

    ERROR: Could not find a version that satisfies the requirement tensordict==0.6.2 (from versions: 0.0.1a0, 0.0.1b0, 0.0.1rc0, 0.0.2a0, 0.0.2b0, 0.0.3, 0.1.0, 0.1.1, 0.1.2, 0.8.0, 0.8.1, 0.8.2, 0.8.3)
    ERROR: No matching distribution found for tensordict==0.6.2

解決策 1:
  ソースコードから tensordict をインストールします:

.. code:: bash

    pip uninstall tensordict
    git clone https://github.com/pytorch/tensordict.git
    cd tensordict/
    git checkout v0.6.2
    python setup.py develop
    pip install -v -e .

解決策 2:
  エラーが発生しているコードを一時的に変更します: `tensordict_var` -> `tensordict_var.keys()`


不正なメモリアクセス
---------------------------------

ロールアウト中に ``CUDA error: an illegal memory access was encountered`` のようなエラーメッセージに遭遇した場合は、使用している vLLM バージョン固有のトラブルシューティング手順について vLLM のドキュメントを確認してください。

チェックポイント
------------------------

モデルチェックポイントを huggingface safetensor 形式に変換したい場合は、``verl/model_merger`` を参照してください。


Triton の `compile_module_from_src` エラー
------------------------------------------------

以下のようなスタックトレースに似た triton コンパイルエラーに遭遇した場合は、フューズされたカーネルのジャストインタイムコンパイルを無効にするために、``use_torch_compile`` フラグを https://verl.readthedocs.io/en/latest/examples/config.html に従って設定してください。

.. code:: bash

  File "/data/lbh/conda_envs/verl/lib/python3.10/site-packages/triton/runtime/jit.py", line 345, in <lambda>
    return lambda *args, **kwargs: self.run(grid=grid, warmup=False, *args, **kwargs)
  File "/data/lbh/conda_envs/verl/lib/python3.10/site-packages/triton/runtime/autotuner.py", line 338, in run
    return self.fn.run(*args, **kwargs)
  File "/data/lbh/conda_envs/verl/lib/python3.10/site-packages/triton/runtime/jit.py", line 607, in run
    device = driver.active.get_current_device()
  File "/data/lbh/conda_envs/verl/lib/python3.10/site-packages/triton/runtime/driver.py", line 23, in __getattr__
    self._initialize_obj()
  File "/data/lbh/conda_envs/verl/lib/python3.10/site-packages/triton/runtime/driver.py", line 20, in _initialize_obj
    self._obj = self._init_fn()
  File "/data/lbh/conda_envs/verl/lib/python3.10/site-packages/triton/runtime/driver.py", line 9, in _create_driver
    return actives[0]()
  File "/data/lbh/conda_envs/verl/lib/python3.10/site-packages/triton/backends/nvidia/driver.py", line 371, in __init__
    self.utils = CudaUtils()  # TODO: make static
  File "/data/lbh/conda_envs/verl/lib/python3.10/site-packages/triton/backends/nvidia/driver.py", line 80, in __init__
    mod = compile_module_from_src(Path(os.path.join(dirname, "driver.c")).read_text(), "cuda_utils")
  File "/data/lbh/conda_envs/verl/lib/python3.10/site-packages/triton/backends/nvidia/driver.py", line 57, in compile_module_from_src
    so = _build(name, src_path, tmpdir, library_dirs(), include_dir, libraries)
  File "/data/lbh/conda_envs/verl/lib/python3.10/site-packages/triton/runtime/build.py", line 48, in _build
    ret = subprocess.check_call(cc_cmd)
  File "/data/lbh/conda_envs/verl/lib/python3.10/subprocess.py", line 369, in check_call
    raise CalledProcessError(retcode, cmd)

Train バッチサイズ、ミニバッチサイズ、マイクロバッチサイズの違いは何ですか？
------------------------------------------------------------------------------------------

この図は、異なるバッチサイズ構成間の関係を示しています。

https://excalidraw.com/#json=pfhkRmiLm1jnnRli9VFhb,Ut4E8peALlgAUpr7E5pPCA

.. image:: https://github.com/user-attachments/assets/16aebad1-0da6-4eb3-806d-54a74e712c2d

トレーニングジョブのパフォーマンスを分析するために Ray タイムラインを生成するにはどうすればよいですか？
------------------------------------------------------------------------------------------

Ray タイムラインファイルを生成するには、設定項目 ``ray_init.timeline_json_file`` を JSON ファイルパスに設定できます。
例：

.. code:: bash

    ray_init.timeline_json_file=/tmp/ray_timeline.json
  
このファイルは、トレーニングジョブの終了時に指定されたパスに生成されます。
`chrome://tracing` や Perfetto UI などのツールを使用して、Ray タイムラインファイルを表示できます。

この図は、4 GPU を搭載した 1 ノードでのトレーニングジョブから生成された Ray タイムラインファイルを示しています

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray_timeline.png?raw=true

wandb のプロキシのみを設定するにはどうすればよいですか？
------------------------------------------------------------------------------------------

wandb にアクセスするためにプロキシが必要な場合は、トレーニングジョブスクリプトに以下の設定を追加できます。
グローバルの `https_proxy` 環境変数を使用するのと比較して、この方法は ChatCompletionScheduler のような他の HTTP リクエストを混乱させることがありません。

.. code:: bash

  +trainer.wandb_proxy=http://<your proxy and port>

推論と学習のシーケンスの不一致（高い actor/grad_norm）
------------------------------------------------------------------------------------------

トレーニング中に actor/grad_norm メトリックが継続的に増加する問題に遭遇した場合、これは推論エンジンと学習の間で大きな精度不一致が発生していることが原因である可能性があります。このことを確認するために、次のパラメーターを使用できます:

.. code:: bash

    actor_rollout_ref.rollout.calculate_log_probs=True

このパラメーターを追加すると、推論と学習間の精度差を検証するために使用できる `training/rollout_probs_diff_mean` のようなメトリックが追加されます。

通常、`training/rollout_probs_diff_mean` の値は 0.005 未満である必要があります。この値が 0.01 を超えている場合、推論エンジンに精度問題があることを示しています。
精度問題は、以下の条件下で発生することが知られています:

1. A100、L20、B200 などの非 Hopper アーキテクチャ GPU の使用。

2. 推論エンジンとして vLLM の `issue 22103 <https://github.com/vllm-project/vllm/issues/22103>`_ を使用している場合。

3. 入力テキストと出力テキストが長い場合（例：Qwen3 などの推論モデルを使用したマルチターンシナリオでの RL トレーニング）。

これら 3 つの条件すべてが満たされ、`rollout_probs_diff_mean` が高すぎる値であることが確認された場合、精度問題を解決するために次のパラメーターを追加することが推奨されます:

.. code:: bash

    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_cascade_attn=True

この問題の根本原因は、vLLM が使用するフラッシュアテンションのバグです。これは修正されましたが、最新バージョンの vLLM (v0.10.2) にはまだリリースされていません。
この問題の詳細な説明については、`Fix LSE output error in FA2 kv-split <https://github.com/vllm-project/flash-attention/pull/87>`_ を参照してください。

vLLM がこの修正を含む新しいバージョンをリリースするまで、回避策として上記の構成を使用してカスケードアテンションを無効にすることをお勧めします。