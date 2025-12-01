Installation
============

Requirements
------------

- **Python**: バージョン >= 3.10
- **CUDA**: バージョン >= 12.8

verl はさまざまなバックエンドをサポートしています。現在、以下の設定が利用可能です。

- トレーニング用: **FSDP** および **Megatron-LM** (オプション)
- ロールアウト生成用: **SGLang**, **vLLM**, **TGI**

バックエンドエンジンの選択
----------------------------

1. トレーニング:

調査、研究、およびさまざまなモデル、データセット、RLアルゴリズムのプロトタイピングには、**FSDP** バックエンドの使用を推奨します。FSDP バックエンドの使用ガイドは、`:doc:`FSDP Workers<../workers/fsdp_workers>` で確認できます。

より優れたスケーラビリティを追求するユーザーには、**Megatron-LM** バックエンドの使用を推奨します。現在、`Megatron-LM v0.13.1 <https://github.com/NVIDIA/Megatron-LM/tree/core_v0.13.1>`_ をサポートしています。Megatron-LM バックエンドの使用ガイドは、`:doc:`Megatron-LM Workers<../workers/megatron_workers>` で確認できます。


2. 推論 (Inference):

推論においては、vllm 0.8.3 以降のバージョンで安定性が確認されています。最適なパフォーマンスを得るために、環境変数 `VLLM_USE_V1=1` を有効にすることを推奨します。

SGLang については、詳細なインストールと使用方法については `:doc:`SGLang Backend<../workers/sglang_worker>` を参照してください。SGLang ロールアウトは現在集中的に開発が進められており、多くの高度な機能と最適化を提供しています。問題の報告やフィードバックは、`SGLang Issue Tracker <https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/issues/106>`_ 経由でご協力をお願いします。

Hugging Face TGI (Text Generation Inference) の統合は、通常、デバッグや単一 GPU での探索に使用されます。

Docker イメージからのインストール
-------------------------

v0.6.0 以降、vLLM と SGLang のリリースイメージをベースイメージとして使用しています。

ベースイメージ
::::::::::

- vLLM: https://hub.docker.com/r/vllm/vllm-openai
- SGLang: https://hub.docker.com/r/lmsysorg/sglang

アプリケーションイメージ
:::::::::::::::::

ベースイメージに、以下のパッケージが追加されます。

- flash_attn
- Megatron-LM
- Apex
- TransformerEngine
- DeepEP

最新の Dockerfile:

- `Dockerfile.stable.vllm <https://github.com/volcengine/verl/blob/main/docker/Dockerfile.stable.vllm>`_
- `Dockerfile.stable.sglang <https://github.com/volcengine/verl/blob/main/docker/Dockerfile.stable.sglang>`_

すべての事前ビルド済みイメージは dockerhub で利用可能です: `verlai/verl <https://hub.docker.com/r/verlai/verl>`_。例: ``verlai/verl:sgl055.latest``, ``verlai/verl:vllm011.latest``。

開発および CI で使用される最新のイメージは、GitHub ワークフローで確認できます。

- `.github/workflows/vllm.yml <https://github.com/volcengine/verl/blob/main/.github/workflows/vllm.yml>`_
- `.github/workflows/sgl.yml <https://github.com/volcengine/verl/blob/main/.github/workflows/sgl.yml>`_


Docker からのインストール
::::::::::::::::::::::::

目的の Docker イメージをプルし、目的の推論フレームワークとトレーニングフレームワークをインストールした後、以下の手順で実行できます。

1. 目的の Docker イメージを起動し、アタッチします。

.. code:: bash

    docker create --runtime=nvidia --gpus all --net=host --shm-size="10g" --cap-add=SYS_ADMIN -v .:/workspace/verl --name verl <image:tag> sleep infinity
    docker start verl
    docker exec -it verl bash


2.	提供されているイメージを使用する場合、依存関係なしで verl 自体をインストールするだけで済みます。

.. code:: bash

    # 開発版 (nightly version) をインストールします (推奨)
    git clone https://github.com/volcengine/verl && cd verl
    pip3 install --no-deps -e .

[オプション] 異なるフレームワークを切り替えて使用したい場合は、以下のコマンドで verl をインストールできます。

.. code:: bash

    # 開発版 (nightly version) をインストールします (推奨)
    git clone https://github.com/volcengine/verl && cd verl
    pip3 install -e .[vllm]
    pip3 install -e .[sglang]


カスタム環境からのインストール
---------------------------------------------

利便性のために docker イメージの使用を推奨します。ただし、環境が docker イメージと互換性がない場合は、python 環境に verl をインストールすることもできます。

.. note::

    - 詳細な情報は Dockerfile に記載されています。各 Dockerfile（例: `verl0.6-cu128-torch2.8.0-fa2.7.4 Dockerfile.base <https://github.com/volcengine/verl/blob/v0.6.0/docker/verl0.6-cu128-torch2.8.0-fa2.7.4/Dockerfile.base>`_）で例を確認できます。


前提条件 (Pre-requisites)
:::::::::::::::::::::::::

トレーニングおよび推論エンジンがハードウェアサポートをより効果的かつ高速に利用するためには、CUDA/cuDNN やその他の依存関係が必要です。
一部の依存関係は、他のパッケージをインストールする際に意図せず上書きされることがあるため、これらは `:ref:`Post-installation` ステップに配置されています。

.. note::

    - 以下のインストール手順は、最新バージョンの verl に対する推奨設定です。

    独自の環境をカスタマイズする場合は、厳密な制約を無視してください。

以下の前提条件をインストールする必要があります。

- **CUDA**: バージョン >= 12.8
- **cuDNN**: バージョン >= 9.10.0
- **Apex**

Docker イメージでは CUDA 12.8 以上を使用することが推奨されます。他のバージョンの CUDA については、`NVIDIA の公式ウェブサイト <https://developer.nvidia.com/cuda-toolkit-archive>`_ を参照してください。

.. code:: bash

    # 任意のディレクトリに変更します。verl ソースコードディレクトリ内は推奨されません
    wget https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/cuda-repo-ubuntu2204-12-8-local_12.8.1-570.124.06-1_amd64.deb
    dpkg -i cuda-repo-ubuntu2204-12-8-local_12.8.1-570.124.06-1_amd64.deb
    cp /var/cuda-repo-ubuntu2204-12-8-local/cuda-*-keyring.gpg /usr/share/keyrings/
    apt-get update
    apt-get -y install cuda-toolkit-12-8
    update-alternatives --set cuda /usr/local/cuda-12-8


cuDNN は以下のコマンドでインストールできます。他のバージョンの cuDNN については、`NVIDIA の公式ウェブサイト <https://developer.nvidia.com/rdp/cudnn-archive>`_ を参照してください。

.. code:: bash

    # 任意のディレクトリに変更します。verl ソースコードディレクトリ内は推奨されません
    wget https://developer.download.nvidia.com/compute/cudnn/9.10.2/local_installers/cudnn-local-repo-ubuntu2204-9.10.2_1.0-1_amd64.deb
    dpkg -i cudnn-local-repo-ubuntu2204-9.10.2_1.0-1_amd64.deb
    cp /var/cudnn-local-repo-ubuntu2204-9.10.2/cudnn-*-keyring.gpg /usr/share/keyrings/
    apt-get update
    apt-get -y install cudnn-cuda-12

依存関係のインストール
::::::::::::::::::::

.. note::

    verlとその依存関係をインストールするには、新しくクリーンな conda 環境を使用することを推奨します。

    **推論フレームワークは pytorch のバージョンを厳しく制限し、注意を払わないとインストール済みの pytorch を直接上書きすることに注意してください。**

    これに対処するため、インストール済みの pytorch を維持したい場合は、まず推論フレームワークをそれが必要とする pytorch と共にインストールすることが推奨されます。vLLMの場合、既存の pytorch を使用したい場合は、公式の指示に従ってください:
    `Use an existing PyTorch installation <https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html#build-wheel-from-source>`_ 。


1. まず、環境を管理するために conda の使用を推奨します。

.. code:: bash

   conda create -n verl python==3.12
   conda activate verl


2. 次に、verl で提供されている ``install.sh`` スクリプトを実行します。

.. code:: bash

    # verl conda env がアクティブになっていることを確認してください
    # megatron と共に実行する必要がある場合
    bash scripts/install_vllm_sglang_mcore.sh
    # または、FSDP のみで実行する必要がある場合
    USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh


このステップでエラーが発生した場合は、スクリプトを確認し、スクリプト内の手順を手動で実行してください。

[オプション] NVIDIA Apex は Megatron-LM トレーニングで推奨されますが、FSDP バックエンドのみを使用する場合は必要ありません。
以下のコマンドでインストールできますが、この手順には非常に長い時間がかかる可能性があることに注意してください。インストールプロセスを高速化するために ``MAX_JOBS`` 環境変数を設定することが推奨されますが、メモリが過負荷になりマシンがハングするのを避けるため、大きすぎる値は設定しないでください。

.. code:: bash

    # 任意のディレクトリに変更します。verl ソースコードディレクトリ内は推奨されません
    git clone https://github.com/NVIDIA/apex.git && \
    cd apex && \
    MAX_JOB=32 pip install -v --disable-pip-version-check --no-cache-dir --no-build-isolation --config-settings "--build-option=--cpp_ext" --config-settings "--build-option=--cuda_ext" ./

verlのインストール
::::::::::::

最新バージョンの verl をインストールする最良の方法は、ソースからクローンしてインストールすることです。そうすれば、独自のポストトレーニングジョブに合わせてコードを修正できます。

.. code:: bash

   git clone https://github.com/volcengine/verl.git
   cd verl
   pip install --no-deps -e .


ポストインストール
:::::::::::::::::

他のパッケージのインストール中に、インストールされたパッケージが上書きされないようにしてください。

確認すべきパッケージは以下のとおりです。

- **torch** および torch シリーズ
- **vLLM**
- **SGLang**
- **pyarrow**
- **tensordict**
- **nvidia-cudnn-cu12**: Magetron バックエンド用

verl 実行中にパッケージバージョンの問題が発生した場合は、古いものを更新してください。


AMD GPU を使用したインストール - ROCM カーネルサポート
------------------------------------------------------------------

ROCM プラットフォームを使用して AMD GPU (MI300) で実行する場合、上記の方法で verl を実行することはできません。代わりに、以下の手順に従って Docker をビルドして実行する必要があります。AMD GPU を使用して verl を実行する際に問題が発生した場合は、ご遠慮なく私 (`Yusheng Su <https://yushengsu-thu.github.io/>`_) までご連絡ください。

AMD ROCm 用の Docker: `docker/Dockerfile.rocm <https://github.com/volcengine/verl/blob/main/docker/Dockerfile.rocm>`_
::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

.. code-block:: bash

    #  リポジトリディレクトリ内で Docker をビルドします:
    # docker build -f docker/Dockerfile.rocm -t verl-rocm:03.04.2015 .
    # docker images # 構築した docker が見つかります
    FROM rocm/vllm:rocm6.2_mi300_ubuntu20.04_py3.9_vllm_0.6.4

    # 作業ディレクトリの設定
    # WORKDIR $PWD/app

    # 環境変数の設定
    ENV PYTORCH_ROCM_ARCH="gfx90a;gfx942"

    # vllm のインストール
    RUN pip uninstall -y vllm && \
        rm -rf vllm && \
        git clone -b v0.6.3 https://github.com/vllm-project/vllm.git && \
        cd vllm && \
        MAX_JOBS=$(nproc) python3 setup.py install && \
        cd .. && \
        rm -rf vllm

    # プロジェクトディレクトリ全体をコピー
    COPY . .

    # 依存関係のインストール
    RUN pip install "tensordict<0.6" --no-deps && \
        pip install accelerate \
        codetiming \
        datasets \
        dill \
        hydra-core \
        liger-kernel \
        numpy \
        pandas \
        datasets \
        peft \
        "pyarrow>=15.0.0" \
        pylatexenc \
        "ray[data,train,tune,serve]" \
        torchdata \
        transformers \
        wandb \
        orjson \
        pybind11 && \
        pip install -e . --no-deps

イメージのビルド
::::::::::::::::::::::::

.. code-block:: bash

    docker build -t verl-rocm .

コンテナの起動
::::::::::::::::::::::::::::

.. code-block:: bash

    docker run --rm -it \
      --device /dev/dri \
      --device /dev/kfd \
      -p 8265:8265 \
      --group-add video \
      --cap-add SYS_PTRACE \
      --security-opt seccomp=unconfined \
      --privileged \
      -v $HOME/.ssh:/root/.ssh \
      -v $HOME:$HOME \
      --shm-size 128G \
      -w $PWD \
      verl-rocm \
      /bin/bash

ルートモードを希望せず、ユーザーを割り当てたい場合は、上記の docker 起動スクリプトに ``-e HOST_UID=$(id -u)`` と ``-e HOST_GID=$(id -g)`` を追加してください。

AMD GPU を使用する verl は、現在、トレーニングエンジンとして FSDP、推論エンジンとして vLLM および SGLang をサポートしています。Megatron は将来サポートする予定です。