verl のパフォーマンスチューニング（AMD (ROCm カーネル) 向け）
=====================================================

最終更新日: 11/13/2025.

著者: `Yang Wang <https://github.com/YangWang92/>`_, `Songlin Jiang <https://github.com/HollowMan6/>`_

AMD MI3xx シリーズ GPU のための vLLM スリープモードの使用
--------------------------------------------------------------

デフォルトでは、verl は vLLM にスリープモードを有効にすることを要求します。これにより、vLLM はロールアウト後に GPU メモリを CPU メモリにオフロードできるようになります。この機能は、vLLM バージョン 0.11.0 以降のために vLLM のメインブランチにマージされています。

現時点では、vLLM のメインブランチを使用し、ソースコードからビルドするか、vLLM バージョン 0.11.0 以降が利用可能になったときに vLLM 用に事前にビルドされた ROCm wheel から直接インストールすることができます。

1. vLLM リポジトリをクローンし、以下のコマンドでビルドします。

.. code-block:: bash

    git clone https://github.com/vllm-project/vllm.git
    cd vllm
    git reset --hard 4ca5cd5740c0cd7788cdfa8b7ec6a27335607a48 # 必要に応じて、これ以降のコミットを使用しても構いません
    python -m pip install -r requirements/rocm.txt
    VLLM_TARGET_DEVICE=rocm ROCM_PATH=/opt/rocm/ python3 setup.py develop

2. さらに、ROCm バージョンが ROCm 7.0 以上であることを推奨します。

アップグレード後、`こちらのスクリプト <https://github.com/EmbeddedLLM/inference-experiment/tree/main/sleep_mode>`_ を試すことで、スリープモードが機能しているかどうかを確認できます。

スリープモードが機能していれば、スリープ後にメモリ使用量が減少するのが確認できるはずです。

vLLM パッチを適用し、インストールを完了した後、verl でスリープモードを有効にしてメモリオーバーヘッドを削減できます。これにより、verl はロールアウト中に未使用の GPU メモリをオフロードできるようになり、長文コンテキストのトレーニングやマルチノード強化学習中のメモリフットプリントを大幅に削減できます。


CUDA グラフの有効化と ROCm 関連の問題の回避策
--------------------------------------------------------------

ROCm における CUDA グラフキャプチャの潜在的な問題により、vLLM の CUDA グラフ機能は、AMD プラットフォーム上の verl において vLLM V1 モードで複数ノードに対して有効にできないことが判明しました。これにより、ロールアウトパフォーマンスが大幅に低下します。

私たちの調査によると、ROCm は CUDA グラフを使用して大規模バッチをキャプチャしようとすると、予期しないクラッシュを引き起こす可能性があります。回避策の 1 つは、``actor_rollout_ref.rollout.cudagraph_capture_sizes`` を ``[1, 2, 4, 8, 16, 32, 64]`` のような値に設定することです（これは GPU メモリサイズによって変更してください）。

その後、verl の設定ファイルで ``actor_rollout_ref.rollout.enforce_eager`` を ``False`` に設定することで、CUDA グラフを有効にすることを選択できます。