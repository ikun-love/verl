マルチノードでのトレーニング
==================================

最終更新日: 2025/06/10。

Author: `Xibin Wu <https://github.com/wuxibin89>`_, `Yusheng Su <https://yushengsu-thu.github.io/>`_.

オプション 1: 手動で起動
------------------------------

マルチノードの Ray クラスターを設定
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
1. ``ray start --head --dashboard-host=0.0.0.0`` でヘッドノードを起動します。ここで重要となるアドレスは 2 つあります。

- GCS アドレス: ワーカーノードが接続するために使用する ``ray start --address=<address>`` の `<address>`。
- ダッシュボードアドレス: クラスターにジョブを投入するために使用する `<address>:8265`。

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/head.png?raw=true

2. 上記で取得した `<address>` を使用して ``ray start --address=<address>`` でワーカーノードを起動します。

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/worker.png?raw=true

3. ``ray status`` を実行すると、クラスターが 2 ノードで構成されていることが確認できます。

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/status.png?raw=true

4. さらに、ブラウザで取得したアドレスを使用してダッシュボードにアクセスすることも可能です。

*ダッシュボードにアクセスするにはファイアウォールルールの設定が必要になる場合があります。問題が発生した場合は、ネットワーク管理者に連絡してください。*

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/overview.png?raw=true

Ray クラスターにジョブを投入
~~~~~~~~~~~~~~~~~~~~~~~~~
1. 取得したダッシュボードアドレスを使用して、Ray ジョブをクラスターに投入します。

.. code-block:: bash

    ray job submit --address="http://127.0.0.1:8265" \
        --runtime-env=verl/trainer/runtime_env.yaml \
        --no-wait \
        -- \
        python3 -m verl.trainer.main_ppo \
        trainer.n_gpus_per_node=8 \
        trainer.nnodes=2 \
        ...

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/submit.png?raw=true

2. 次のコマンドでジョブのステータスを確認できます。

- ray job list: クラスターに投入されたすべてのジョブを一覧表示します。
- ray job logs <Submission ID>: ジョブのログを照会します。
- ray job status <Submission ID>: ジョブのステータスを照会します。
- ray job stop <Submission ID>: ジョブの停止を要求します。
- ray job list | grep submission_id | grep JobStatus | grep RUNNING | grep -oP 'raysubmit_[^'\''"]+' | head -n 1: 実行中の最新のジョブ投入 ID を取得します。
- ray job logs <Submission ID> --follow: ``--follow`` パラメータを ray job logs コマンドに追加することで、連続的なログストリーミングを有効にできます。

3. ドライバー/タスク/アクターのログは ``/tmp/ray/session_latest/logs/`` からもアクセス可能で、ドライバーログは ``job-driver-raysubmit_<Submission ID>.log`` です。

4. マルチノードトレーニングにおいては、ジョブ情報をより構造化された方法で確認できるため、ダッシュボードからジョブの詳細を確認することを強く推奨します。

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/job.png?raw=true
.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/job_detail.png?raw=true

オプション 2: Kubernetes またはクラウド上の SkyPilot 経由で起動
------------------------------------------------------

.. note::
   すぐに使用できる SkyPilot のサンプル設定は、ディレクトリ `examples/skypilot/ <https://github.com/volcengine/verl/tree/main/examples/skypilot>`_ にあります。
   
   - ``verl-ppo.yaml`` - GSM8K データセットを使用した PPO トレーニング
   - ``verl-grpo.yaml`` - MATH データセットを使用した GRPO トレーニング  
   - ``verl-multiturn-tools.yaml`` - マルチターンツール使用のトレーニング
   
   詳細な使用方法については、`SkyPilot examples README <https://github.com/volcengine/verl/tree/main/examples/skypilot>`_ を参照してください。

ステップ 1: SkyPilot のセットアップ
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
SkyPilot はさまざまなクラウドをサポートできます。ここでは GCP を例として使用します。`skypilot のインストール <https://docs.skypilot.co/en/latest/getting-started/installation.html>`_

.. code-block:: bash

    conda create -y -n sky python=3.10
    conda activate sky
    pip install "skypilot[gcp]"

    conda install -c conda-forge google-cloud-sdk
    gcloud init

    # 認証ファイルがない場合に実行します。
    # これにより ~/.config/gcloud/application_default_credentials.json が生成されます。
    gcloud auth application-default login

    # GCP 認証情報が正しく設定されているか確認します。
    sky check gcp

.. image:: https://github.com/yottalabsai/open-source/blob/main/static/verl/setup_skypilot.png?raw=true

ステップ 2: データセットの準備
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   git clone https://github.com/volcengine/verl.git
   cd examples/data_preprocess
   python3 gsm8k.py --local_save_dir ~/data/gsm8k


ステップ 3: SkyPilot を使用したジョブの投入
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
1. 次の内容で SkyPilot YAML ``verl-cluster.yml`` を作成します。

.. parsed-literal:: workdir: .  カレントディレクトリのすべてのデータをリモートクラスターに同期します。

.. code-block:: yaml

   resources:
     accelerators: L4:1 # 各ノードに 1 基の L4 GPU
     image_id: docker:verlai/verl:base-verl0.5-cu126-cudnn9.8-torch2.7.0-fa2.7.4
     memory: 64+        # 各ノードに 64 GB メモリ
     ports: 8265        # Ray ダッシュボード用のポートを開放

   num_nodes: 2         # クラスターサイズ

   # --------------- 作業ディレクトリの同期 (workdir) ---------------
   # リモートクラスターに同期するローカルの作業ディレクトリを定義します。
   # ここで '.' は、sky submit コマンドが現在実行されているディレクトリを同期することを意味します。
   workdir: .

   # --------------- (secrets) ---------------
   secrets:
     ## wandb API キー ##
     WANDB_API_KEY: null

   # --------------- ファイルマウント/データアップロード (file_mounts) ---------------
   # データセット (gsm8k フォルダー) がローカルにある場合、リモートクラスターにアップロードする必要があります。
   file_mounts:
     # リモートパス (リモートユーザーのホームディレクトリからの相対パス): ローカルパス
     # /remote/dir1/file: /local/dir1/file
     data/gsm8k: ~/data/gsm8k

   # --------------- 環境設定 (setup) ---------------
   # リモートクラスターの各ノードで実行され、環境を設定するコマンド (例: 依存関係のインストール)。これらは Docker 内で直接実行されます。
   setup: |
     rm -rf verl
     git clone https://github.com/volcengine/verl.git
     cd verl
     pip3 install -v -e .[vllm]

   # --------------- 実行コマンド (run) ---------------
   # リモートクラスターで実際に実行されるタスクコマンド。
   # このスクリプトは、まず Ray クラスターを起動します (ヘッドノードとワーカーノードで実行される Ray start コマンドは異なります)。
   # その後、トレーニングスクリプトはヘッドノードでのみ実行されます (SKYPILOT_NODE_RANK == 0)。
   run: |
     # SkyPilot によって注入される環境変数からヘッドノードの IP とノード総数を取得します。
     head_ip=`echo "$SKYPILOT_NODE_IPS" | head -n1`
     num_nodes=`echo "$SKYPILOT_NODE_IPS" | wc -l` # ここでは num_nodes は 2 になるはずです。

     # wandb ログイン
     python3 -c "import wandb; wandb.login(relogin=True, key='$WANDB_API_KEY')"

     # ノードの役割に基づいて Ray を起動します (Head=0, Worker>0)。
     # このロジックは標準的な Ray クラスター起動スクリプトです。
     if [ "$SKYPILOT_NODE_RANK" == "0" ]; then
       # ヘッドノードが Ray Head を起動します。
       echo "Starting Ray head node..."
       # 重複起動を防ぐために、Ray Head が既に実行されていないか確認します。
       ps aux | grep ray | grep 6379 &> /dev/null ||  ray start --head --disable-usage-stats \
             --port=6379 \
             --dashboard-host=0.0.0.0 \
             --dashboard-port=8265

       # すべてのワーカーノードがクラスターに参加するのを待ちます。
       while [ $(ray nodes | grep NODE_ID | wc -l) -lt $num_nodes ]; do
         echo "Waiting for all nodes to join... ($(ray nodes | grep NODE_ID | wc -l)/$num_nodes)"
         sleep 5
       done

       # ヘッドノードがトレーニングスクリプトを実行します。
       echo "Executing training script on head node..."

       python3 -m verl.trainer.main_ppo \
        data.train_files=data/gsm8k/train.parquet \
        data.val_files=data/gsm8k/test.parquet \
        data.train_batch_size=256 \
        data.max_prompt_length=512 \
        data.max_response_length=256 \
        actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.actor.ppo_mini_batch_size=64 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
        critic.optim.lr=1e-5 \
        critic.model.path=Qwen/Qwen2.5-0.5B-Instruct \
        critic.ppo_micro_batch_size_per_gpu=4 \
        algorithm.kl_ctrl.kl_coef=0.001 \
        trainer.logger=['console','wandb'] \
        trainer.val_before_train=False \
        trainer.default_hdfs_dir=null \
        trainer.n_gpus_per_node=1 \
        trainer.nnodes=2 \
        trainer.save_freq=20 \
        trainer.test_freq=20 \
        trainer.total_epochs=2 \
        trainer.project_name=verl_examples \
        trainer.experiment_name=experiment_name_gsm8k

     else
       # Ray Head の起動を待ちます。
       sleep 10 # Head の起動完了を確実にするため、待機時間を増やします。
       # ワーカーノードが Ray Worker を起動します。
       echo "Starting Ray worker node..."

       # 重複起動を防ぐために、Ray Worker が既に実行されていないか確認します。
       ps aux | grep ray | grep $head_ip:6379 &> /dev/null || ray start --address $head_ip:6379 --disable-usage-stats

       # Worker が Head に正常に接続する時間を確保するため、`ray start` の後にスリープを追加します。
       sleep 5 # Worker が Head に正常に接続する時間を確保します。
     fi

     # ワーカーノードにはコマンドが追加されません。ワーカーの主なタスクは Ray を起動し、ヘッドノードからのタスク割り当てを待機することです。
     echo "Node setup and Ray start script finished for rank $SKYPILOT_NODE_RANK."


.. code-block:: bash

    export WANDB_API_KEY=<your-wandb-api-key>
    sky launch -c verl --secret WANDB_API_KEY verl-cluster.yml

.. image:: https://github.com/yottalabsai/open-source/blob/main/static/verl/running_job.png?raw=true
.. image:: https://github.com/yottalabsai/open-source/blob/main/static/verl/running_job_1.png?raw=true
.. image:: https://github.com/yottalabsai/open-source/blob/main/static/verl/finished.png?raw=true

**GCP でクラスターを確認**

.. image:: https://github.com/yottalabsai/open-source/blob/main/static/verl/gcp_instances.png?raw=true

**Ray ダッシュボードを確認**

GCP のヘッドノードを使用して、RAY ダッシュボードでクラスターを確認できます。

```console
$ sky status --endpoint 8265 verl
1.2.3.4:8265
```

.. image:: https://github.com/yottalabsai/open-source/blob/main/static/verl/ray_dashboard_overview.png?raw=true
.. image:: https://github.com/yottalabsai/open-source/blob/main/static/verl/ray_dashboard_jobs.png?raw=true
.. image:: https://github.com/yottalabsai/open-source/blob/main/static/verl/ray_dashboard_cluster.png?raw=true


**モデルのチェックポイントを確認**

.. code-block:: bash

    # ヘッドノードにログイン
    ssh verl
    # グローバルステップは変動します。トレーニングログから正しいパスを見つけてください。
    cd ~/sky_workdir/checkpoints/verl_examples/gsm8k/
    # その後、内容をリストしてチェックポイントを見つけます。例:
    ls -R .

.. image:: https://github.com/yottalabsai/open-source/blob/main/static/verl/saved_model.png?raw=true


オプション 3: Slurm 経由で起動
------------------------------

Ray は、Slurm 上で Ray クラスターを起動するための `こちら <https://docs.ray.io/en/latest/cluster/vms/user-guides/community/slurm.html>`_ の公式チュートリアルをユーザーに提供しています。私たちは、以下の手順でマルチノード設定の Slurm クラスター上で :doc:`GSM8K の例 <../examples/gsm8k_example>` を検証しました。

1. [オプション] クラスターが `Apptainer または Singularity <https://apptainer.org/docs/user/main/>`_ をサポートしており、それを使用したい場合は、Verl の Docker イメージを Apptainer イメージに変換します。または、クラスターで利用可能なパッケージマネージャーを使用して環境を設定するか、利用可能な他のコンテナーランタイム (例: `Slurm の OCI サポート <https://slurm.schedmd.com/containers.html>`_ 経由) を使用します。

.. code:: bash

    apptainer pull /your/dest/dir/vemlp-th2.4.0-cu124-vllm0.6.3-ray2.10-te1.7-v0.0.3.sif docker://verlai/verl:vemlp-th2.4.0-cu124-vllm0.6.3-ray2.10-te1.7-v0.0.3

2. データセットとモデルのチェックポイントを準備するには、:doc:`GSM8K の例 <../examples/gsm8k_example>` に従います。

3. `examples/slurm/ray_on_slurm.slurm <https://github.com/volcengine/verl/blob/main/examples/slurm/ray_on_slurm.slurm>`_ をクラスター固有の情報で変更します。

4. `sbatch` を使用してジョブスクリプトを Slurm クラスターに投入します。

Slurmクラスターの設定は異なる場合があることに注意してください。問題が発生した場合は、一般的な注意事項について Ray の `Slurm ユーザーガイド <https://docs.ray.io/en/latest/cluster/vms/user-guides/community/slurm.html>`_ を参照してください。

Slurm リソースの仕様を変更した場合は、必要に応じてジョブスクリプト内の環境変数を更新してください。


オプション 4: dstack 経由で起動
------------------------------

`dstackai/dstack <https://github.com/dstackai/dstack>`_ は、K8S や Slurm を使用せずに、クラウドプロバイダーやオンプレミス環境全体で分散トレーニングを簡素化するオープンソースのコンテナーオーケストレーターです。

前提条件
~~~~~~~~~~~~
dstack が `インストール <https://dstack.ai/docs/installation>`_ されたら、``dstack init`` でディレクトリをリポジトリとして初期化します。

.. code-block:: bash

    mkdir myproject && cd myproject
    dstack init

**フリートの作成**

分散トレーニングジョブを投入する前に、`dstack` の `フリート <https://dstack.ai/docs/concepts/fleets>`_ を作成します。

Ray クラスタータスクの実行
~~~~~~~~~~~~~~~~~~~~~~

フリートが作成されたら、Ray クラスタータスクを定義します。例: ``ray-cluster.dstack.yml``:

.. code-block:: yaml

    type: task
    name: ray-verl-cluster

    nodes: 2

    env:
        - WANDB_API_KEY
        - PYTHONUNBUFFERED=1
        - CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    
    image: verlai/verl:app-verl0.6-transformers4.56.1-sglang0.5.2-mcore0.13.0-te2.2
    commands:
        - git clone https://github.com/volcengine/verl
        - cd verl
        - pip install --no-deps -e .
        - pip install hf_transfer hf_xet
        - |
        if [ $DSTACK_NODE_RANK = 0 ]; then
            python3 examples/data_preprocess/gsm8k.py --local_save_dir ~/data/gsm8k
            python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen2.5-7B-Instruct')" 
            ray start --head --port=6379;
        else
            ray start --address=$DSTACK_MASTER_NODE_IP:6379
        fi

    # Ray ダッシュボードポートを開放
    ports:
        - 8265

    resources:
        gpu: 80GB:8
        shm_size: 128GB

    # インスタンス上のチェックポイントを保存
    volumes:
        - /checkpoints:/checkpoints

ここで、`dstack apply` を実行すると、Ray のダッシュボードポートが自動的に `localhost:8265` に転送されます。

.. code-block:: bash

    dstack apply -f ray-cluster.dstack.yml

`dstack apply` がアタッチされている限り、`localhost:8265` を使用して Ray ジョブを投入し、実行させることができます。

Ray ジョブの投入
~~~~~~~~~~~~~~~

Ray ジョブを投入する前に、ローカルに `ray` をインストールする必要があります。
   
.. code-block:: shell

    pip install ray

これで、`localhost:8265` で利用可能な Ray クラスターにトレーニングジョブを投入できます。
   
.. code-block:: shell

    $ RAY_ADDRESS=http://localhost:8265
    $ ray job submit \
        -- python3 -m verl.trainer.main_ppo \
        data.train_files=/root/data/gsm8k/train.parquet \
        data.val_files=/root/data/gsm8k/test.parquet \
        data.train_batch_size=256 \
        data.max_prompt_length=512 \
        data.max_response_length=256 \
        actor_rollout_ref.model.path=Qwen/Qwen2.5-7B-Instruct \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.actor.ppo_mini_batch_size=64 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
        critic.optim.lr=1e-5 \
        critic.model.path=Qwen/Qwen2.5-7B-Instruct \
        critic.ppo_micro_batch_size_per_gpu=4 \
        algorithm.kl_ctrl.kl_coef=0.001 \
        trainer.project_name=ppo_training \
        trainer.experiment_name=qwen-2.5-7B \
        trainer.val_before_train=False \
        trainer.n_gpus_per_node=8 \
        trainer.nnodes=2 \
        trainer.default_local_dir=/checkpoints \
        trainer.save_freq=10 \
        trainer.test_freq=10 \
        trainer.total_epochs=15 2>&1 | tee verl_demo.log \
        trainer.resume_mode=disable


dstack の動作の詳細については、その `ドキュメンテーション <https://dstack.ai/docs>`_ を確認してください。

デバッグ方法
---------------------


Ray 分散デバッガー VSCode 拡張機能 (推奨)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. Ray 2.39 以降では、Anyscale が `Ray 分散デバッガー <https://docs.ray.io/en/latest/ray-observability/ray-distributed-debugger.html>`_ VSCode 拡張機能を導入しました。拡張機能のインストール手順に従ってから、取得したダッシュボード URL を使用してクラスターを追加します。

   .. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/debugger.png?raw=true
      :alt: Ray 分散デバッガー VSCode 拡張機能のスクリーンショット

2. 前提条件。

   以下がインストールされていることを確認してください (詳細については拡張機能の README を参照)。

   - Visual Studio Code  
   - `ray[default]` >= 2.9.1  
   - `debugpy` >= 1.8.0  

   .. image:: https://github.com/aoshen524/verl/blob/main/docs/start/c7098b755ff689859837773a916c857.png?raw=true
      :alt: VSCode と Ray の前提条件

3. 環境変数。

   ポストモーテムデバッグを有効にするには、以下を設定します。

   .. code-block:: bash

      export RAY_DEBUG_POST_MORTEM=1

   .. admonition:: 注意
      :class: important

      Ray を起動する前に、レガシーフラグをすべて削除してください。

      - `RAY_DEBUG=legacy`  
      - `--ray-debugger-external`

4. ブレークポイントの設定コード内に `breakpoint()` を挿入し、クラスターにジョブを投入します。その後、拡張機能にブレークポイント情報が表示されます。

   1. リモート関数内に `breakpoint()` 呼び出しを挿入します。  
   2. クラスターにジョブを投入します。  

   拡張機能はアクティブなブレークポイントを検出し、VSCode に表示します。

   .. image:: https://github.com/aoshen524/verl/blob/main/docs/start/4ddad74395c79a1402331c0ce73316f.png?raw=true
      :alt: VSCode で検出されたブレークポイント

   **注意:** ブレークポイントは、`@ray.remote` でデコレートされた関数内でのみサポートされます。

5. デバッガーの起動。

   コマンドラインから直接ジョブを実行します (``launch.json`` は使用しないでください)。

   .. code-block:: bash

      python job.py

6. ブレークポイントへのアタッチ。

   プロセスが最初の `breakpoint()` に到達したら、VSCode サイドバーにある Ray Distributed Debugger アイコンをクリックしてデバッガーにアタッチします。

   .. image:: https://github.com/aoshen524/verl/blob/main/docs/start/4ddad74395c79a1402331c0ce73316f.png?raw=true
      :alt: VSCode デバッガーを Ray プロセスにアタッチ中

7. 複数の breakpoint() を使用したデバッグ。

   後続のタスクについては、現在のデバッガーセッションを切断してから、拡張機能アイコンを再度クリックして次のブレークポイントにアタッチします。

   .. image:: https://github.com/aoshen524/verl/blob/main/docs/start/6e83c910a62c82fecb89c6619e001cd.png?raw=true
      :alt: デバッガーの切断と再接続

レガシー Ray デバッガー
~~~~~~~~~~~~~~~~~~~
1. Ray には、分散アプリケーションのデバッグを可能にする組み込みのレガシー `デバッガー <https://docs.ray.io/en/latest/ray-observability/user-guides/debug-apps/ray-debugging.html>`_ があります。デバッガーを有効にするには、Ray クラスターを ``RAY_DEBUG=legacy`` および ``--ray-debugger-external`` で起動します。

.. code-block:: bash

    # ヘッドノードの起動
    RAY_DEBUG=legacy ray start --head --dashboard-host=0.0.0.0 --ray-debugger-external
    # ワーカーノードの起動
    RAY_DEBUG=legacy ray start --address='10.124.46.192:6379' --ray-debugger-external

2. コード内に breakpoint() を設定し、クラスターにジョブを投入します。その後、``ray debug`` を実行してブレークポイントを待ちます。

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/legacy.png?raw=true


AMD クラスターでのマルチノードトレーニング
---------------------------------------------------------------------------------------

Slurm を使用して、Docker/Podman コンテナーで AMD クラスター上でマルチノードトレーニングを実行したい場合は、次のスクリプトを使用できます。

AMD GPU を使用して verl を実行する際に問題が発生した場合は、`Yusheng Su <https://yushengsu-thu.github.io/>`_ に連絡してください。

.. note::
    1. 次のスクリプトでは ``podman`` または ``docker`` を使用する必要があります。Apptainer スクリプトは後日リリースします。
    2. ``podman`` を使用したい場合は、スクリプト内の ``docker`` を ``podman`` に置き換えてください。

スクリプトには以下のステップが含まれます。

1. SLURM 設定
2. 環境設定
3. Docker/Podman コンテナー設定
4. Ray クラスター初期化
5. データ前処理
6. モデル設定
7. トレーニング起動


slurm\_script.sh
~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

    #!/bin/bash

    #SBATCH --job-name=verl-ray-on-slurm
    #SBATCH --nodes=2
    #SBATCH --ntasks-per-node=2
    #SBATCH --mem=200G
    #SBATCH --time=30-00:00:00
    #SBATCH --gpus-per-node=8
    #SBATCH --cpus-per-task=28
    #SBATCH --output=../verl_log/slurm-%j.out
    #SBATCH --error=../verl_log/slurm-%j.err
    #SBATCH --nodelist=gpu-[0,1]


    # 必要なモジュールのロード
    ### このセットアップを実行
    # [クラスター]: docker を使用
    # docker pull docker.io/rocm/vllm:rocm6.2_mi300_ubuntu20.04_py3.9_vllm_0.6.4


    ##########################################################################
    ###次の設定は、異なるプロジェクトとクラスターで設定する必要があります###
    ##########################################################################

    ### プロジェクト
    CONTAINER_NAME="multinode_verl_training"
    IMG="verl.rocm"
    DOCKERFILE="docker/Dockerfile.rocm"
    # echo $PWD
    verl_workdir="${HOME}/projects/verl_upstream"
    export TRANSFORMERS_CACHE="${HOME}/.cache/huggingface"
    export HF_HOME=$TRANSFORMERS_CACHE

    ### クラスターネットワーク設定
    export NCCL_DEBUG=TRACE
    export GPU_MAX_HW_QUEUES=2
    export TORCH_NCCL_HIGH_PRIORITY=1
    export NCCL_CHECKS_DISABLE=1
    # export NCCL_IB_HCA=rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7 
    export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9
    export NCCL_IB_GID_INDEX=3
    export NCCL_CROSS_NIC=0
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    export NCCL_PROTO=Simple
    export RCCL_MSCCL_ENABLE=0
    export TOKENIZERS_PARALLELISM=false
    export HSA_NO_SCRATCH_RECLAIM=1
    ##########################################################################

    ### ROCm およびトレーニングスクリプト用
    export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export ROCR_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES
    export CUDA_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES


    # Docker コンテナーのビルドと起動
    srun bash -c "
        # エラー発生時に終了
        set -e 

        # ぶら下がっているイメージ (タグが <none> のイメージ) をクリーンアップします
        docker image prune -f

        # docker を事前にプルする必要があります
        docker pull docker.io/rocm/vllm:rocm6.2_mi300_ubuntu20.04_py3.9_vllm_0.6.4
        
        if ! docker images --format \"{{.Repository}}:{{.Tag}}\" | grep -q \"${IMG}\"; then
            echo \"Building ${IMG} image...\"
            docker build -f \"${DOCKERFILE}\" -t \"${IMG}\" .
        else
            echo \"${IMG} image already exists, skipping build\"
        fi

        # 既存のコンテナーを削除します
        docker rm \"${CONTAINER_NAME}\" 2>/dev/null || true

        # ネットワークデバイスの確認
        ibdev2netdev

        # docker の起動
        docker run --rm -d \
        -e HYDRA_FULL_ERROR=1 \
        -e HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES} \
        -e ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES} \
        -e CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} \
        -e NCCL_DEBUG=${NCCL_DEBUG} \
        -e GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES} \
        -e TORCH_NCCL_HIGH_PRIORITY=${TORCH_NCCL_HIGH_PRIORITY} \
        -e NCCL_CHECKS_DISABLE=${NCCL_CHECKS_DISABLE} \
        -e NCCL_IB_HCA=${NCCL_IB_HCA} \
        -e NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX} \
        -e NCCL_CROSS_NIC=${NCCL_CROSS_NIC} \
        -e CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS} \
        -e NCCL_PROTO=${NCCL_PROTO} \
        -e RCCL_MSCCL_ENABLE=${RCCL_MSCCL_ENABLE} \
        -e TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM} \
        -e HSA_NO_SCRATCH_RECLAIM=${HSA_NO_SCRATCH_RECLAIM} \
        -e TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE} \
        -e HF_HOME=${HF_HOME} \
        --network host \
        --device /dev/dri \
        --device /dev/kfd \
        --device /dev/infiniband \
        --group-add video \
        --cap-add SYS_PTRACE \
        --security-opt seccomp=unconfined \
        --privileged \
        -v \${HOME}:\${HOME} \
        -v \${HOME}/.ssh:/root/.ssh \
        -w \"${verl_workdir}\" \
        --shm-size 128G \
        --name \"${CONTAINER_NAME}\" \
        \"${IMG}\" \
        tail -f /dev/null

        echo \"Container setup completed\"
    "
        # (オプション): ルートモードを希望せず、ユーザーを自分で指定する必要がある場合
        # 上記の docker launch スクリプトに `-e HOST_UID=$(id -u)` および `-e HOST_GID=$(id -g)` を追加してください。 





    ### トレーニングの前に Ray を起動します

    # ノード名の取得
    nodes_array=($(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' '))

    head_node=${nodes_array[0]}
    head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)

    # head node の IP にスペース文字が含まれていることが検出された場合、
    # ipv4 アドレスに変換します。このステップはオプションです。
    if [[ "$head_node_ip" == *" "* ]]; then
        IFS=' ' read -ra ADDR <<<"$head_node_ip"
    if [[ ${#ADDR[0]} -gt 16 ]]; then
        head_node_ip=${ADDR[1]}
    else
        head_node_ip=${ADDR[0]}
    fi
        echo "IPV6 address detected. We split the IPV4 address as $head_node_ip"
    fi

    port=6379
    ip_head=$head_node_ip:$port
    export ip_head
    echo "IP Head: $ip_head"

    # Ray 初期化前に環境変数を設定する必要があります

    # すべての環境変数の出力
    printenv

    echo "Starting HEAD at $head_node"
    srun --nodes=1 --ntasks=1 -w "$head_node" \
        docker exec "${CONTAINER_NAME}" \
            ray start --head --node-ip-address="$head_node_ip" --port=$port \
            --dashboard-port=8266 \
            --num-cpus "${SLURM_CPUS_PER_TASK}" --num-gpus "${SLURM_GPUS_PER_NODE}" --block &
    # オプションですが、特定のバージョンの Ray (< 1.0) では役立つ場合があります。
    sleep 10

    # ヘッドノード以外のノード数
    worker_num=$((SLURM_JOB_NUM_NODES - 1))

    for ((i = 1; i <= worker_num; i++)); do
        node_i=${nodes_array[$i]}
        echo "Debug: Starting worker on node_i = ${node_i}"
        if [ -z "$node_i" ]; then
            echo "Error: Empty node name for worker $i"
            continue
        fi
        echo "Starting WORKER $i at $node_i"
        srun --nodes=1 --ntasks=1 -w "$node_i" \
            docker exec "${CONTAINER_NAME}" \
                ray start --address "$ip_head" --num-cpus "${SLURM_CPUS_PER_TASK}" --num-gpus "${SLURM_GPUS_PER_NODE}" --block &
        sleep 5
    done




    # Ray 初期化テスト (上記実行でエラーがないか確認します)
    echo "Testing Ray initialization in the slurm nodes..."
    docker exec "${CONTAINER_NAME}" python3 -c '
    import ray
    try:
        ray.init(address="auto")
        print("\n=== Ray Cluster Status ===")
        print(f"Number of nodes: {len(ray.nodes())}")
        for node in ray.nodes():
            print("Node: {}, Status: {}".format(node["NodeManagerHostname"], node["Alive"]))
            # print(f"Node: {node}")
        ray.shutdown()
        print("Ray initialization successful!")
    except Exception as e:
        print(f"Ray initialization failed: {str(e)}")
    '
    echo "=== Ray test completed ==="
    ######



    # データ前処理の実行

    echo "Starting data preprocessing..."
    docker exec "${CONTAINER_NAME}" \
        python3 "examples/data_preprocess/gsm8k.py" "--local_save_dir" "../data/gsm8k"

    echo "Starting data preprocessing..."
    docker exec "${CONTAINER_NAME}" \
        python3 "examples/data_preprocess/math_dataset.py" "--local_dir" "../data/math"

    train_files="../data/gsm8k/train.parquet"
    val_files="../data/gsm8k/test.parquet"

    # モデルのダウンロードとテスト
    echo "Loading model..."
    docker exec "${CONTAINER_NAME}" \
        python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen2-7B-Instruct')"
    MODEL_PATH="Qwen/Qwen2-7B-Instruct"

    # pipeline テスト後にモデルパスを設定
    MODEL_PATH="Qwen/Qwen2.5-0.5B-Instruct"

    echo "== Data and model loading Done =="

    echo "Start to train..."

    docker exec "${CONTAINER_NAME}" \
        python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen2-7B-Instruct')"
    MODEL_PATH="Qwen/Qwen2-7B-Instruct"


    PYTHONUNBUFFERED=1 srun --overlap --nodes=${SLURM_NNODES} --ntasks=1 -w "$head_node" \
        docker exec "${CONTAINER_NAME}" \
        python3 -m verl.trainer.main_ppo \
        data.train_files=$train_files \
        data.val_files=$val_files \
        data.train_batch_size=1024 \
        data.max_prompt_length=1024 \
        data.max_response_length=1024 \
        actor_rollout_ref.model.path=$MODEL_PATH \
        actor_rollout_ref.model.enable_gradient_checkpointing=False \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=256 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        critic.optim.lr=1e-5 \
        critic.model.use_remove_padding=True \
        critic.model.path=$MODEL_PATH \
        critic.model.enable_gradient_checkpointing=False \
        critic.ppo_micro_batch_size_per_gpu=8 \
        critic.model.fsdp_config.param_offload=False \
        critic.model.fsdp_config.optimizer_offload=False \
        algorithm.kl_ctrl.kl_coef=0.0001 \
        trainer.critic_warmup=0 \
        trainer.logger='["console","wandb"]' \
        trainer.project_name='verl_example' \
        trainer.experiment_name='Qwen2.5-32B-Instruct_function_rm' \
        trainer.n_gpus_per_node=${SLURM_GPUS_PER_NODE} \
        trainer.val_before_train=False \
        trainer.nnodes=${SLURM_NNODES} \
        trainer.save_freq=-1 \
        trainer.test_freq=10 \
        trainer.total_epochs=15


上記 slurm\_script.sh を使用してマルチノードトレーニングを実行
~~~~~~~~~~~~~~~~~~~~
sbatch するだけです: slurm\_script.sh

.. code-block:: bash

    sbatch slurm_script.sh