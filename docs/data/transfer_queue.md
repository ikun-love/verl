# TransferQueue データシステム

最終更新日: 2025/11/17

本ドキュメントでは、効率的な事後学習（post-training）のための非同期ストリーミングデータ管理システムである [TransferQueue](https://github.com/TransferQueue/TransferQueue) について紹介します。

<h2 id="overview"> 概要</h2>

TransferQueue は、パノラマなデータ可視化機能とストリーミングスケジューリング機能を備えた高性能なデータストレージおよび転送モジュールであり、事後学習ワークフローにおける効率的なデータフローに最適化されています。

<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/tq_arch.png?raw=true" width="70%">
</p>

TransferQueue は、**きめ細かなサンプルレベル**のデータ管理機能と、**（転送中の）ロードバランシング**機能を提供し、計算タスク間の明示的なデータ依存関係を切り離すデータゲートウェイとして機能します。これにより、Divide-and-Conquer（分割統治）アプローチが可能になり、アルゴリズムコントローラの設計が大幅に簡素化されます。

<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/main_func.png?raw=true" width="70%">
</p>

<h2 id="updates"> 更新情報</h2>

 - **2025年11月10日**: TransferQueueController からデータ取得ロジックを分離しました [PR#101](https://github.com/TransferQueue/TransferQueue/pull/101)。これにより、独自の `Sampler` を実装してデータの消費方法を制御できるようになりました。
 - **2025年11月5日**: KVベースのストレージバックエンドとの統合を簡素化する `KVStorageManager` を提供しました [PR#96](https://github.com/TransferQueue/TransferQueue/pull/96)。最初に利用可能になった KV ベースのバックエンドは [Yuanrong](https://gitee.com/openeuler/yuanrong-datasystem) です。
 - **2025年11月4日**: データパーティション機能が [PR#98](https://github.com/TransferQueue/TransferQueue/pull/98) で利用可能になりました。これにより、学習/検証/テストデータセットを管理するための論理的なデータパーティションを定義できるようになりました。
 - **2025年10月25日**: ストレージバックエンドがプラグイン方式になりました [PR#66](https://github.com/TransferQueue/TransferQueue/pull/66)。独自のストレージバックエンドを TransferQueue に統合できるようになりました！
 - **2025年10月21日**: verl への公式統合が完了しました [verl/pulls/3649](https://github.com/volcengine/verl/pull/3649)。今後の PR では、単一コントローラアーキテクチャを最適化し、データフローと制御フローを完全に分離します。
 - **2025年7月22日**: Zhihu 上で一連の中国語ブログを公開しました: <a href="https://zhuanlan.zhihu.com/p/1930244241625449814">Zhihu 1</a>、<a href="https://zhuanlan.zhihu.com/p/1933259599953232589">2</a>。
 - **2025年7月21日**: verl コミュニティで RFC（Request for Comments）を開始しました [verl/RFC#2662](https://github.com/volcengine/verl/discussions/2662)。
 - **2025年7月2日**: 論文 [AsyncFlow](https://arxiv.org/abs/2507.01663) を公開しました。

<h2 id="components"> コンポーネント</h2>

### 制御プレーン: パノラマデータ管理

制御プレーンでは、`TransferQueueController` が、各学習サンプルの**生産ステータス**と**消費ステータス**をメタデータとして追跡します。必要なすべてのデータフィールドが準備完了になったとき（つまり、`TransferQueueStorageManager` に書き込まれたとき）、そのデータサンプルをダウンストリームタスクが消費できると判断されます。

消費ステータスについては、各計算タスク（例: `generate_sequences`、`compute_log_prob` など）ごとの消費記録を記録します。これにより、異なる計算タスクが同じデータフィールドを必要とする場合でも、互いに干渉することなく独立してデータを消費できます。

<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/control_plane.png?raw=true" width="70%">
</p>

データ取得プロセスをよりカスタマイズ可能にするために、ユーザーが独自のデータ取得および消費ロジックを定義できる `Sampler` クラスが提供されます。詳細は [Customize](#customize) セクションを参照してください。

> 今後、制御プレーンで**ロードバランシング**と**動的バッチング**機能のサポートを予定しています。さらに、各ランクが単一コントローラによって調整されるのではなく、データ取得を自己管理する分離型フレームワーク（disaggregated frameworks）向けのデータ管理サポートも提供予定です。

### データプレーン: 分散データストレージ

データプレーンでは、ユーザーの要件に応じて TransferQueue がさまざまなストレージバックエンドと統合できるように、プラグイン可能な設計を提供しています。

具体的には、コア API を以下のように定義する `TransferQueueStorageManager` 抽象クラスを提供します。

- `async def put_data(self, data: TensorDict, metadata: BatchMeta) -> None`
- `async def get_data(self, metadata: BatchMeta) -> TensorDict`
- `async def clear_data(self, metadata: BatchMeta) -> None`

このクラスは、TransferQueue システム内でのコアな相互作用ロジックをカプセル化します。独自のストレージバックエンドを統合するには、単純なサブクラスを作成するだけで済みます。詳細は [Customize](#customize) セクションを参照してください。

現在、以下のストレージバックエンドをサポートしています。

- SimpleStorageUnit: 最小限のデータ形式の制約と簡単な使いやすさを備えた、基本的な CPU メモリストレージ。
- [Yuanrong](https://gitee.com/openeuler/yuanrong-datasystem): HBM/DRAM/SSD を含む階層的なストレージインターフェイスを提供する、Ascend ネイティブのデータシステム。
- [MoonCakeStore](https://github.com/kvcache-ai/Mooncake) (WIP): RDMA 転送を GPU と DRAM 間でサポートする、高性能な KV ベースの階層型ストレージ。
- [Ray Direct Transport](https://docs.ray.io/en/master/ray-core/direct-transport.html) ([WIP](https://github.com/TransferQueue/TransferQueue/pull/108)): Ray がオブジェクトを Ray アクター間で直接保存および転送できるようにする Ray の新機能。

この中で、`SimpleStorageUnit` がデフォルトのストレージバックエンドとして機能し、`AsyncSimpleStorageManager` クラスによって調整されます。各ストレージユニットは個別のノード上にデプロイでき、分散データ管理を可能にします。

`SimpleStorageUnit` は、以下のような 2D データ構造を採用しています。

- 各行はトレーニングサンプルに対応し、対応するグローバルバッチ内での一意のインデックスが割り当てられます。
- 各列は、計算タスクのための入力/出力データフィールドに対応します。

このデータ構造の設計は、事後学習プロセスの計算特性（各トレーニングサンプルがタスクパイプラインを介してリレー方式で生成される）に基づいており、正確なアドレッシング能力を提供するため、ストリーミング方式でのきめ細かな並行データ読み書き操作を可能にします。

<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/data_plane.png?raw=true" width="70%">
</p>

### ユーザーインターフェイス: 非同期および同期クライアント

TransferQueue システムの相互作用ワークフローは次のとおりです。

1. プロセスが `TransferQueueController` に対して読み取り要求を送信します。
2. `TransferQueueController` は、各サンプル（行）の生産および消費メタデータをスキャンし、ロードバランシングポリシーに従ってマイクロバッチのメタデータを動的に組み立てます。このメカニズムにより、サンプルレベルのデータスケジューリングが可能になります。
3. プロセスは、コントローラから提供されたメタデータを使用して、分散ストレージユニットから実際のデータを取得します。

TransferQueue の使用を簡素化するために、このプロセスを `AsyncTransferQueueClient` および `TransferQueueClient` にカプセル化しました。これらのクライアントは、非同期と同期の両方のインターフェイスを提供し、ユーザーがフレームワークに TransferQueue を容易に統合できるようにします。

> 将来的には、[issue#85](https://github.com/TransferQueue/TransferQueue/issues/85) および [verl/RFC#2662](https://github.com/volcengine/verl/discussions/2662) で議論されているように、分離型フレームワーク向けに `StreamingDataLoader` インターフェイスを提供予定です。この抽象化を活用することで、各ランクは PyTorch の `DataLoader` のように自動的に独自のデータを取得できます。TransferQueue システムが、異なる並列化戦略によって引き起こされる基盤となるデータスケジューリングと転送ロジックを処理し、分離型フレームワークの設計を大幅に簡素化します。

<h2 id="show-cases">🔥 ユースケース</h2>

### 一般的な使用法

主な相互作用ポイントは、TransferQueue システムとの通信インターフェイスとして機能する `AsyncTransferQueueClient` および `TransferQueueClient` です。

コアインターフェイス:

- (async_)get_meta(data_fields: list[str], batch_size:int, global_step:int, get_n_samples:bool, task_name:str) -> BatchMeta
- (async_)get_data(metadata:BatchMeta) -> TensorDict
- (async_)put(data:TensorDict, metadata:BatchMeta, global_step)
- (async_)clear(global_step: int)

詳細なチュートリアルと API ドキュメントをまもなく公開予定です。


### verl の例

TransferQueue を verl に統合する主な動機は、単一コントローラである `RayPPOTrainer` の**データ転送ボトルネックを緩和する**ことです。現在、すべての `DataProto` オブジェクトは `RayPPOTrainer` を通過させる必要があり、システム全体の事後学習に関する単一障害点となっています。

![verl_dataflow_DataProto](https://github.com/TransferQueue/community_doc/blob/main/docs/verl_workflow.jpeg?raw=true)


TransferQueue を活用することで、以下の点によってエクスペリエンスデータの転送とメタデータのディスパッチを分離します。

- `DataProto` を `BatchMeta`（メタデータ）および `TensorDict`（実際のデータ）構造体に置き換える
- BatchMeta を介して verl の元のディスパッチ/収集ロジックを維持する（単一コントローラでのデバッグ容易性を維持）
- TransferQueue の分散ストレージユニットによってデータ転送を高速化する

![verl_dataflow_TransferQueue](https://github.com/TransferQueue/community_doc/blob/main/docs/verl_workflow_with_tq.jpeg?raw=true)


[recipe](https://github.com/TransferQueue/TransferQueue/tree/dev/recipe/simple_use_case) を参照すると、async および sync の両方のシナリオで verl の使用法を模倣していることがわかります。公式な verl との統合は [verl/pulls/3649](https://github.com/volcengine/verl/pull/3649) で利用可能になっています（さらなる最適化のための PR が続く予定です）。


### Python パッケージの使用
```bash
pip install TransferQueue==0.1.1.dev2
```

### ソースコードからの wheel パッケージのビルド

ソースコードからビルドおよびインストールするには、次の手順に従います。
1. GitHub リポジトリからソースコードをクローンします
   ```bash
   git clone https://github.com/TransferQueue/TransferQueue/
   cd TransferQueue
   ```

2. 依存関係のインストール
   ```bash
   pip install -r requirements.txt
   ```

3. ビルドとインストール
   ```bash
   python -m build --wheel
   pip install dist/*.whl
   ```

<h2 id="performance">📊 パフォーマンス</h2>

<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/performance_0.1.1.dev2.png?raw=true" width="100%">
</p>

> 注: 上記の TransferQueue のベンチマークは、私たちの素朴な `SimpleStorageUnit` バックエンドに基づいています。高性能なストレージバックエンドを導入し、シリアル化/デシリアル化を最適化することで、さらに優れたパフォーマンスを達成できると予想しています。コミュニティからの貢献を心より歓迎します！

詳細なパフォーマンスベンチマークについては、[こちらのブログ](https://www.yuque.com/haomingzi-lfse7/hlx5g0/tml8ke0zkgn6roey?singleDoc#) を参照してください。

<h2 id="customize"> 🛠️ TransferQueue のカスタマイズ</h2>

### 独自のデータ取得ロジックの定義

`BaseSampler` 抽象クラスを提供しており、以下のインターフェイスを定義しています。

```python3
@abstractmethod
def sample(
    self,
    ready_indexes: list[int],
    batch_size: int,
    *args: Any,
    **kwargs: Any,
) -> tuple[list[int], list[int]]:
    """準備完了のインデックスからバッチのインデックスをサンプリングします。

    Args:
        ready_indexes: 対応するサンプルのすべての必須フィールドが生成され、
        対応するタスクで消費済みとしてマークされていないグローバルインデックスのリスト。
        batch_size: 選択するサンプルの数
        *args: 特定のサンプラー実装のための追加の位置引数
        **kwargs: 特定のサンプラー実装のための追加のキーワード引数

    Returns:
        batch_size の長さのサンプリングされたグローバルインデックスのリスト
        消費済みとしてマークされるべきグローバルインデックスの長さ batch_size のリスト
        （将来的に再度取得されることはない）

    Raises:
        ValueError: batch_sizeが無効であるか、ready_indexesが不足している場合
    """
    raise NotImplementedError("Subclasses must implement sample")
```

この設計では、2つの戻り値によってデータ取得とデータ消費を分離しており、サンプルの置換を容易に制御できます。`SequentialSampler` および `GRPOGroupNSampler` という 2 つのリファレンス設計を実装しています。

`Sampler` クラスまたはインスタンスは、初期化時に `TransferQueueController` に渡される必要があります。各 `get_meta` 呼び出し中に、動的なサンプリングパラメータを `Sampler` に提供できます。

```python3
from transfer_queue import TransferQueueController, TransferQueueClient, GRPOGroupNSampler, process_zmq_server_info

# オプション 1: サンプラークラスを TransferQueueController に渡す
controller = TransferQueueController.remote(GRPOGroupNSampler)

# オプション 2: サンプラーインスタンスを TransferQueueController に渡す (カスタム設定が必要な場合)
your_own_sampler = YourOwnSampler(config)
controller = TransferQueueController.remote(your_own_sampler)

# サンプラーの使用
batch_meta = client.get_meta(
    data_fields=["input_ids", "attention_mask"],
    batch_size=8,
    partition_id="train_0",
    task_name="generate_sequences",
    sampling_config={"n_samples_per_prompt": 4}  # 必要なサンプリングパラメータをここに入力
)
```

### 新しいストレージバックエンドの統合方法

データプレーンは次のように構成されています。
```text
  transfer_queue/
  ├── storage/
  │   ├── __init__.py
  │   │── simple_backend.py             # SimpleStorageUnit、StorageUnitData、StorageMetaGroup
  │   ├── managers/                     # マネージャーは TQ システムとの相互作用ロジックをカプセル化する上位レベルのインターフェイスです。
  │   │   ├── __init__.py
  │   │   ├──base.py                    # TransferQueueStorageManager, KVStorageManager
  │   │   ├──simple_backend_manager.py  # AsyncSimpleStorageManager
  │   │   ├──yuanrong_manager.py        # YuanrongStorageManager
  │   │   ├──mooncake_manager.py        # MooncakeStorageManager
  │   │   └──factory.py                 # TransferQueueStorageManagerFactory
  │   └── clients/                      # クライアントはターゲットのストレージバックエンドを直接操作する低レベルのインターフェイスです。
  │   │   ├── __init__.py
  │   │   ├── base.py                   # TransferQueueStorageKVClient
  │   │   ├── yuanrong_client.py         # YRStorageClient
  │   │   ├── mooncake_client.py         # MooncakeStoreClient
  │   │   └── factory.py                # TransferQueueStorageClientFactory
```

カスタムストレージバックエンドと TransferQueue を統合するには、まず `TransferQueueStorageManager` から継承するサブクラスを実装することから始めます。このサブクラスは、TransferQueue システムとターゲットストレージバックエンド間のアダプターとして機能します。KV ベースのストレージバックエンドの場合、すべての KV ベースのバックエンドで一般的なマネージャーとして機能できる `KVStorageManager` から継承するだけで済みます。

分散ストレージバックエンドには、ストレージシステムのインターフェイスとして機能する独自のネイティブクライアントが付属していることがよくあります。このような場合、`storage/clients` ディレクトリに提供されている例に従って、このクライアントの低レベルアダプターを作成できます。

`StorageManager` と `StorageClient` の両方でファクトリクラスが提供されており、容易な統合が促進されます。ファクトリクラスに必要なパラメータの説明を追加することは、全体的なユーザーエクスペリエンスを向上させるのに役立ちます。



<h2 id="citation"> 引用</h2>
このリポジトリが役立つと思われる場合は、論文を引用していただけると幸いです。

```bibtex
@article{han2025asyncflow,
  title={AsyncFlow: An Asynchronous Streaming RL Framework for Efficient LLM Post-Training},
  author={Han, Zhenyu and You, Ansheng and Wang, Haibo and Luo, Kui and Yang, Guang and Shi, Wenqi and Chen, Menglong and Zhang, Sicheng and Lan, Zeshun and Deng, Chunshi and others},
  journal={arXiv preprint arXiv:2507.01663},
  year={2025}
}
```