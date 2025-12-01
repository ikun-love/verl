Ascend SGLangバックエンドによるクイックスタート
==================================================

最終更新日: 09/25/2025.

Verl で、HUAWEI Ascend デバイスのサポートを追加しました。

ハードウェア サポート
-----------------------------------

Atlas 200T A2 Box16

Atlas 900 A2 PODc

Atlas 800T A3


インストール
-----------------------------------

基本環境の準備
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

+----------+-------------+
| software | version     |
+----------+-------------+
| Python   | == 3.11     |
+----------+-------------+
| CANN     | == 8.3.RC1  |
+----------+-------------+
| HDK      | == 25.3.RC1 |
+----------+-------------+
| torch    | == 2.6.0    |
+----------+-------------+
| torch_npu| == 2.6.0    |
+----------+-------------+

**現在、verl フレームワーク内の sglang NPU バックエンドは、上記の HDK、CANN、および PTA のバージョンのみをサポートしています。商用利用可能なバージョンは 2025 年 10 月にリリースされる予定です。**

verl で `sglang` を正常に使用するには、以下のコマンドを使用して `sglang`、`torch_memory_saver`、および `verl` をインストールする必要があります。

sglang
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: bash
    
    # sglang
    git clone https://github.com/sgl-project/sglang.git
    cd sglang
    mv python/pyproject.toml python/pyproject.toml.backup
    mv python/pyproject_other.toml python/pyproject.toml
    pip install -e "python[srt_npu]"

torch_memory_saver のインストール
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: bash
    
    # torch_memory_saver
    git clone https://github.com/sgl-project/sgl-kernel-npu.git
    cd sgl-kernel-npu
    bash build.sh  -a memory-saver
    pip install output/torch_memory_saver*.whl

verl のインストール
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

    git clone https://github.com/volcengine/verl.git
    cd verl
    pip install --no-deps -e .
    pip install -r requirements-npu.txt 


その他のサードパーティ ライブラリに関する注記
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

+--------------+---------------+
| software     | description   |
+--------------+---------------+
| transformers | v4.56.1       |
+--------------+---------------+
| triton_ascend| v3.2.0        |
+--------------+---------------+

1. `sglang` は `transformers` v4.56.1 に依存します
2. `sglang` は `triton_ascend` v3.2.0 に依存します
3. マルチモーダルモデルは現在サポートされていません。関連するインストールパッケージ `torchvision` および `timm` をアンインストールしてください。

.. code-block:: bash
    
    pip uninstall torchvision
    pip uninstall timm
    pip uninstall triton
    
    pip install transformers==4.56.1
    pip install -i https://test.pypi.org/simple/ triton-ascend==3.2.0.dev20250925


クイックスタート
-----------------------------------
本番環境での使用を開始する前に、Qwen3-8B GRPO のトレーニングを試行して、環境の準備とインストールの正しさを検証することを推奨します。

1. データセットをダウンロードし、計算された RL 報酬に必要なフィールドが含まれるように、データセットを parquet 形式に前処理します。

.. code-block:: bash

    python3 examples/data_preprocess/gsm8k.py --local_save_dir ~/data/gsm8k

2. トレーニングを実行します。

.. code-block:: bash

    bash verl/examples/grpo_trainer/run_qwen3_8b_grpo_sglang_1k_npu.sh