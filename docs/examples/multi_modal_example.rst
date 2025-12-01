Multi-Modal Example Architecture
=================================

最終更新日: 04/28/2025.

Introduction
------------

現在、`verl` はマルチモーダル学習をサポートしています。`fsdp` および `vllm`/`sglang` を使用して、マルチモーダル RL タスクを開始できます。Megatron のサポートも間もなく提供予定です。

以下の手順に従って、マルチモーダル RL タスクを迅速に開始してください。

Step 1: Prepare dataset
-----------------------

.. code:: python

    # $HOME/data/geo3k フォルダに保存されます
    python examples/data_preprocess/geo3k.py

Step 2: Download Model
----------------------

.. code:: bash

    # huggingface からモデルをダウンロードします
    python3 -c "import transformers; transformers.pipeline(model='Qwen/Qwen2.5-VL-7B-Instruct')"

Step 3: Perform GRPO training with multi-modal model on Geo3K Dataset
---------------------------------------------------------------------

.. code:: bash

    # タスクを実行します
    bash examples/grpo_trainer/run_qwen2_5_vl-7b.sh