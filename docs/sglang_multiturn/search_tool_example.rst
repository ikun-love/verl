```rst
=======================
検索ツール統合
=======================

最終更新日: 2025/05/30.

導入
------------
- マルチターン強化学習（Multi-Turn RL）に検索ツール呼び出し機能を追加しました。これにより、モデルはActorのロールアウト中に検索リクエストを開始し、その検索結果をトレーニングに直接利用できるようになりました。**検索ツールとして、ローカルの密ベクトルリトリーバーを使用するほか、独自のローカル検索エンジンと統合することもサポートしています。**

クイック再現手順
------------------

新しいDockerコンテナの作成
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   docker run \
       -it \
       --shm-size 32g \
       --gpus all \
       -v {Huggingface-Cache-Path}:/root/.cache \
       --ipc=host \
       --network=host \
       --privileged \
       --name sglang_{your-name} \
       lmsysorg/sglang:dev \
       /bin/zsh

コンテナを終了した後に再起動する場合:

.. code:: bash

   docker start -i sglang_{your-name}

Pythonの更新とuvを使用した仮想環境の設定
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   apt update
   apt install -y python3.10 python3.10-venv

   # 仮想環境の作成
   python3 -m venv ~/.python/verl-multiturn-rollout

   # 仮想環境のアクティベート
   source ~/.python/verl-multiturn-rollout/bin/activate

   # uvのインストール
   python3 -m pip install uv

verlのアップストリームのインストール
~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   cd ~
   git clone https://github.com/volcengine/verl.git
   cd verl

   # verlのインストール
   python3 -m uv pip install .
   python3 -m uv pip install -r ./requirements_sglang.txt

   # flash-attnの手動インストール
   python3 -m uv pip install wheel
   python3 -m uv pip install packaging
   python3 -m uv pip install flash-attn --no-build-isolation --no-deps

ローカル検索エンジンのセットアップ
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

独自のローカル検索サービスを使用する場合は、この手順をスキップできます。ここでは、search-R1の例で提供されているローカル密ベクトルリトリーバーを選択しました。詳細な手順は、`searchR1 docs <https://raw.githubusercontent.com/PeterGriffinJin/Search-R1/refs/heads/main/docs/retriever.md>`__に記載されています。要点は以下の通りです。

-  GPU版は精度と速度が高く、各GPUは約5〜7 GBのメモリを使用します。
-  CPU版は簡単なテストに使用できますが、検索精度が低く、トレーニングパフォーマンスが低下します。詳細はsearch-R1の`retriever documentation <https://github.com/PeterGriffinJin/Search-R1/blob/main/docs/retriever.md>`__を参照してください。
-  Condaを使用して ``faiss-gpu=1.8.0`` をインストールすることを推奨します。venvを使用するとエラーが発生する可能性があります。

**注**: トレーニングプロセスとローカル検索サービスの両方を起動するには、2つの別々のPython環境を起動します。トレーニングには ``verl-multiturn-rollout`` 環境の ``uv`` を使用し、リトリーバーには ``conda`` を使用して ``faiss-gpu`` をインストールします。

.. code:: bash

   # Minicondaインストーラースクリプトのダウンロード
   wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh

   # バッチモードで$HOME/miniconda3にインストール
   bash ~/miniconda.sh -b -p $HOME/miniconda3

   # condaのアクティベート（現在のシェルでのみ有効）
   eval "$($HOME/miniconda3/bin/conda shell.bash hook)"

   # (オプション) デフォルトのシェルの起動時にcondaを追加
   conda init

   # シェルの設定をリロード
   source ~/.bashrc

   # Python 3.10でretriever環境を作成し、アクティベート
   conda create -n retriever python=3.10 -y
   conda activate retriever

   # PyTorch（GPUサポート付き）および関連ライブラリのインストール
   conda install pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia -y

   # その他のPythonパッケージのインストール
   pip install transformers datasets pyserini huggingface_hub

   # faissのGPU版のインストール
   conda install faiss-gpu=1.8.0 -c pytorch -c nvidia -y

   # APIサービスフレームワークのインストール
   pip install uvicorn fastapi

インデックスとコーパスのダウンロード
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

ローカル検索ファイルはサイズが大きいため、十分なディスク容量を確保してください。ダウンロードサイズは約60〜70 GBで、展開すると約132 GBになります。

.. code:: bash

   conda activate retriever

   save_path=/the/path/to/save
   python examples/sglang_multiturn/search_r1_like/local_dense_retriever/download.py --save_path $save_path
   cat $save_path/part_* > $save_path/e5_Flat.index
   gzip -d $save_path/wiki-18.jsonl.gz

ローカルflat e5検索サーバーの起動
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. 最初の起動時にモデルがダウンロードされ、インデックスがロードされます。
2. ダウンロードを除き、起動には約1〜2分かかります。
3. 起動後、各GPUは約5〜7 GBのメモリを使用し、残りはマルチターンRLトレーニングのために確保されます。

.. code:: bash

   conda activate retriever

   index_file=$save_path/e5_Flat.index
   corpus_file=$save_path/wiki-18.jsonl
   retriever_name=e5
   retriever_path=intfloat/e5-base-v2

   python examples/sglang_multiturn/search_r1_like/local_dense_retriever/retrieval_server.py \
     --index_path $index_file \
     --corpus_path $corpus_file \
     --topk 3 \
     --retriever_name $retriever_name \
     --retriever_model $retriever_path \
     --faiss_gpu

WANDB_API_KEYの設定
~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   export WANDB_API_KEY={YOUR_WANDB_API_KEY}

   # タイムスタンプ関数の定義
   function now() {
       date '+%Y-%m-%d-%H-%M'
   }

**データセットの前処理**
~~~~~~~~~~~~~~~~~~~~~~~~~~

   **注**: 以下のデータ処理およびトレーニングコマンドは、``verl-multiturn-rollout`` 環境内で実行する必要があります。

.. code:: bash

   python3 examples/data_preprocess/preprocess_search_r1_dataset.py

8 x H20でのテスト
~~~~~~~~~~~~~~~~~~

.. code:: bash

   # now() 関数が定義されていることを確認
   # logsディレクトリの作成
   mkdir -p logs

   # GPUを設定し、適切なログパスで実行
   export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

   nohup bash examples/sglang_multiturn/search_r1_like/run_qwen2.5-3b_instruct_search_multiturn.sh \
     trainer.experiment_name=qwen2.5-3b-it_rm-searchR1-like-sgl-multiturn-$(now) \
     > logs/searchR1-like$(now).log 2>&1 &

カスタム検索設定
---------------------------

マルチターン推論を有効にするには、設定ファイルで以下のフィールドを設定します。

.. code:: yaml

   actor_rollout_ref:
     rollout:
       name: "sglang"
       multi_turn:
         enable: True

``examples/sglang_multiturn/config/tool_config/search_tool_config.yaml`` 内で ``retrieval_service_url`` を指定し、コンカレンシーを適切に設定する必要があります。コンカレンシーの詳細については、Sandbox Fusionの例を参照してください。

.. code:: yaml

   tools:
     - class_name: verl.tools.search_tool.SearchTool
       config:
         retrieval_service_url: http://127.0.0.1:8000/retrieve
         num_workers: 120
         rate_limit: 120
         timeout: 30

リトリーバーの入出力形式は以下の通りです。サービスパラメータが一致する場合は、``retrieval_service_url`` のみ変更してください。``search_r1_like_utils.py`` でカスタマイズすることも可能です。

.. code:: python

   入力フォーマット:
   {
     "queries": ["What is Python?", "Tell me about neural networks."],
     "topk": 3,
     "return_scores": true
   }

   出力フォーマット (return_scores=Trueの場合、類似度スコアが返されます):
   {
       "result": [
           [   # 各クエリの結果
               {
                   "document": doc, "score": score
               },
               # ... さらに多くのドキュメント
           ],
           # ... 他のクエリの結果
       ]
   }

注記
-----

1. 合計トレーニング時間は約27時間です。一方、検証データセットは非常に大きく（51 k）、各検証に約6000秒かかります。（そのため、デフォルトで ``val_before_train=False`` になっています）
```