```rst
.. _checkpoint-page:

チェックポイントを使用したフォールトトレラントなトレーニングのサポート
=====================================================

最終更新日: 06/25/2025.

RLHFトレーニングプロセス全体でトレーニングエラーやマシン障害が発生する可能性があるため、損失を最小限に抑えるためにチェックポイントを有効にすることが推奨されます。

APIインターフェースはすでに :ref:`config-explain-page` で一覧表示されており、ここでは繰り返しません。しかし、明確にしておきたい技術的な詳細がいくつかあります。

.. note:: 

    ``checkpoint.contents`` フィールドは、``hf_model`` を除く FSDP チェックポイントには影響しません。他の 3 つのフィールドは保存およびロードのために結合されています。``model``、``optimizer``、``extra`` のすべてを含めることをお勧めします。

チェックポイントの保存ディレクトリ構造
-------------------------------------

一般的に、``ppo_trainer.yaml`` または ``ppo_megatron_trainer.yml`` で宣言されている ``default_local_dir`` がチェックポイント保存時のプレフィックスとして機能します。これは ``checkpoints/${trainer.project_name}/${trainer.experiment_name}`` です。

**FSDP** の内部チェックポイント構造は以下のようになります。

.. code::

    checkpoints/${trainer.project_name}/${trainer.experiment_name}
    ├── global_steps_${i}
    │   ├── actor
    │   │   ├── huggingface      # デフォルトで設定とトークナイザを保存します。checkpoint.contents に ``hf_model`` が含まれる場合、huggingface モデルを保存します
    │   │   └── fsdp_config.json # world_size と fsdp バージョンを含む FSDP 設定ファイル
    │   │   ├── model_world_size_{self.world_size}_rank_{self.rank}.pt
    │   │   ├── optim_world_size_{self.world_size}_rank_{self.rank}.pt
    │   │   └── extra_state_world_size_{self.world_size}_rank_{self.rank}.pt
    │   ├── critic
    │   │   ├── huggingface
    │   │   └── fsdp_config.json
    │   │   ├── model_world_size_{self.world_size}_rank_{self.rank}.pt
    │   │   ├── optim_world_size_{self.world_size}_rank_{self.rank}.pt
    │   │   └── extra_state_world_size_{self.world_size}_rank_{self.rank}.pt
    └── latest_checkpointed_iteration.txt

すべてのモデルシャード、オプティマイザ、および追加の状態（extra states）は、シャーディングされ分散された方法で一緒に保存されます。

一方、**Megatron** の現在のチェックポイント構造は以下のようになります。

.. code::

    checkpoints/${trainer.project_name}/${trainer.experiment_name}
    ├── global_steps_${i}
    │   ├── actor
    │   │   ├── huggingface     # デフォルトで設定とトークナイザを保存します。checkpoint.contents に ``hf_mode`` が含まれる場合、huggingface モデルを保存します
    │   │   └── dist_ckpt       # シャーディングされたモデル/オプティマイザ/rng_states を Megatron と同じ名前で保存します
    │   └── critic
    │   │   ├── huggingface
    │   │   └── dist_ckpt
    └── latest_checkpointed_iteration.txt

FSDP および Megatron チェックポイントを HuggingFace 形式モデルに変換する
-----------------------------------------------------------------

FSDP および Megatron チェックポイントを HuggingFace 形式モデルに変換するためのツールを提供しています。
このツールは ``verl/model_merger`` にあります。チェックポイントに ``fsdp_config.json`` が含まれていない古いバージョンの verl の場合は、レガシーモデルマージャーである ``verl/scripts/legacy_model_merger.py`` を使用できます。

このスクリプトは、チェックポイントの変換と保存を行う `merge` と、マージされたチェックポイントをリファレンスモデルに対して検証する `test` の 2 つの主要なサブコマンドをサポートします。
`merge` サブコマンドの引数は次のとおりです。

.. code:: bash

    usage: python -m verl.model_merger merge [-h] --backend {fsdp,megatron} [--local_dir LOCAL_DIR] [--tie-word-embedding] [--is-value-model] [--use_cpu_initialization] [--target_dir TARGET_DIR]
                         [--hf_upload_path HF_UPLOAD_PATH] [--private]

    options:
    -h, --help            このヘルプメッセージを表示して終了します
    --backend {fsdp,megatron}
                            モデルのバックエンド
    --local_dir LOCAL_DIR
                            保存されたモデルチェックポイントへのパス
    --tie-word-embedding  単語埋め込みの重みをタイ接続（tie）するかどうか（現在 Megatron のみサポート）
    --is-value-model      モデルが値モデルであるかどうか（現在 Megatron のみサポート）
    --use_cpu_initialization
                            モデルの初期化に CPU を使用するかどうか。これは、初期化中に GPU メモリに収まらない大規模モデルに役立ちます。
    --target_dir TARGET_DIR
                            マージされた huggingface モデルを保存するディレクトリ
    --hf_upload_path HF_UPLOAD_PATH
                            アップロード先の Hugging Face リポジトリ ID
    --private             モデルをプライベートな Hugging Face リポジトリにアップロードするかどうか

Megatron チェックポイントをマージする際のコマンド使用例:

.. code:: bash

    python -m verl.model_merger merge \
        --backend megatron \
        --tie-word-embedding \
        --local_dir checkpoints/verl_megatron_gsm8k_examples/qwen2_5_0b5_megatron_saveload/global_step_1/actor \
        --target_dir /path/to/merged_hf_model

Megatron チェックポイントを分散モードでマージする際のコマンド使用例:

.. code:: bash

    torchrun --nproc_per_node 1 --nnodes 8 --node_rank ${RANK} -m verl.model_merger merge \
        --backend megatron \
        --tie-word-embedding \
        --local_dir checkpoints/verl_megatron_gsm8k_examples/qwen2_5_0b5_megatron_saveload/global_step_1/actor \
        --target_dir /path/to/merged_hf_model

FSDP チェックポイントをマージする際のコマンド使用例:

.. code:: bash

    python -m verl.model_merger merge \
        --backend fsdp \
        --local_dir checkpoints/verl_fsdp_gsm8k_examples/qwen2_5_0b5_fsdp_saveload/global_step_1/actor \
        --target_dir /path/to/merged_hf_model


Megatron Merger の詳細
-----------------------

現在のデコーダレイの実装では ``nn.ModuleList`` を使用してレイを格納しているため、すべてのパイプラインパラレリズム（PP）ランクおよびテンソルパラレリズム（VPP）ランクのモデルレイのインデックスは 0 から始まります。

この動作を修正するには 3 つの方法があります。

1. デコーダレイの `state_dict` を変更し、各レイのインデックスにオフセット（``offset``）を追加して ``nn.ModuleList`` の実装を書き直す。
2. チェックポイントを保存する際にレイインデックスを変更し、ロードする際に復元する。
3. チェックポイントマージャーがこの処理を行う。これは `state_dict` からのみ実際の ``offset`` を計算するため、少し複雑です。

現在の実装ではソリューション 2 を採用しています。


HuggingFace から Megatron DistCheckpoint への変換の詳細
--------------------------------------------------------------

モデルが非常に大きい場合は、Megatron の dist-checkpoint を使用してモデルをロードすることを推奨します。
Megatron の dist-checkpoint は、さまざまな種類のモデル並列処理でのロードをサポートしており、元のチェックポイントロードよりも高速です。

元の HuggingFace モデルを Megatron dist-checkpoint に変換するには、``scripts/converter_hf_to_mcore.py`` スクリプトを使用できます。大規模な MoE モデルは、一時的に CPU 初期化でサポートされていますが、これには少し時間がかかります。現在、大規模モデルをサポートするためのより良いソリューションに取り組んでいます。

モデルを変換するためのコマンド例は次のとおりです。

.. code:: bash

    python scripts/converter_hf_to_mcore.py \
        --hf_model_path Qwen/Qwen1.5-MoE-A2.7B-Chat \
        --output_path /mnt/disk/Qwen/Qwen1.5-MoE-A2.7B-Chat \
        --use_cpu_initialization    # MoE モデルでのみ機能します


Deepseekv3 671B のような巨大モデルを分散モードで変換するためのコマンド例は次のとおりです。

.. code:: bash

    torchrun --nproc_per_node 1 --nnodes 8 --node_rank ${RANK} scripts/converter_hf_to_mcore.py \
        --hf_model_path deepseek-ai/DeepSeek-V3 \
        --output_path /mnt/disk/deepseek-ai/DeepSeek-V3 \
        --use_cpu_initialization    # MoE モデルでのみ機能します

元のチェックポイントユーティリティ (Original Checkpoint Utils)
----------------------------------------------------------------

元のチェックポイントユーティリティは、``verl/models/[model]/megatron/checkpoint_utils`` の元のチェックポイント実装を参照しています。
大規模モデルのトレーニングでは ``hf_model`` を毎回保存することは推奨されないため（可能な限りシャーディングされたモデルのみを保存するようにしてください）、現在必要なのは元のチェックポイントユーティリティに含まれる ``[model]_loader.py`` のみです。

.. note:: 

    ``[model]_loader`` は、**ストレージクラスターがすべての計算ノードと接続できる** 環境でのみサポートされることに注意してください。これは、ロードチェックポイントのオーバーヘッドを最小限に抑えるために **シャーディングされたロード方法** を利用するためです。すべてのランクが、すべてのランクからアクセスできる ``state_dict`` から自身のデータをロードします。また、保存された state_dict は DP ランク 0 によってのみ生成されるため、DP ランク間でのブロードキャストの必要もありません。

    **HuggingFace モデルを単一デバイスにしか配置できない** ユーザーのために、``[model]_loader_deprecated`` に元のコストのかかる実装を残しています。この実装では、ランク 0 がすべての重みを各 TP ランクおよび PP ランクにブロードキャストし、その後 DP ランク 0 がすべての DP ランクにブロードキャストします。OOM（Out of Memory）のリスクがあります。

    非推奨のローダーを使用するには、``load_state_dict_to_megatron_llama`` のインポートパッケージを変更してください。
```