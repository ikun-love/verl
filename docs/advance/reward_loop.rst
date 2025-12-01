Reward Loop
===========

.. _yyding: https://yyding1.github.io

Author: `Yuyang Ding <https://yyding1.github.io>`_

最終更新日: 10/23/2025.

.. warning::
   Reward Loop はすぐに使用できますが、将来のリリースで API が変更される可能性があります。

Reward Loop は、より柔軟で使いやすい報酬計算のために設計されています。

**設計目標**:

- 報酬計算の効率化
- より広範な報酬モデルインターフェース（識別モデルと生成モデルを含む）のサポート
- ユーザーカスタマイズされた報酬関数の柔軟性の向上

.. image:: https://github.com/yyDing1/verl-materials/blob/main/reward_loop_overview.svg?raw=true

非同期報酬計算
------------------------

`RewardLoopManager`
~~~~~~~~~~~~~~~~~

Reward Loop は、`run_single` 関数内で各サンプルが非同期に処理されるように、報酬マネージャーの設計をリファクタリングしました。
この非同期設計により、Reward Loop は複数の報酬計算を同時に処理でき、計算効率が大幅に向上します。

.. code:: python

   class RewardLoopManagerBase(ABC):
      async def run_single(self, data: DataProto) -> dict:
         # ... (データ前処理)
         if self.is_async_reward_score:
            result = await self.compute_score(
                  data_source=data_source,
                  solution_str=response_str,
                  ground_truth=ground_truth,
                  extra_info=extra_info,
                  reward_router_address=self.reward_router_address,
                  reward_model_tokenizer=self.reward_model_tokenizer,
            )
         else:
            result = await self.loop.run_in_executor(
                  None,
                  lambda: self.compute_score(
                     data_source=data_source,
                     solution_str=response_str,
                     ground_truth=ground_truth,
                     extra_info=extra_info,
                     reward_router_address=self.reward_router_address,
                     reward_model_tokenizer=self.reward_model_tokenizer,
                  ),
            )
         # ... (報酬後処理)
         return final_result

ユーザー定義の報酬関数は、同期または非同期として実装できます。
`RewardLoopManager` はユーザー定義関数の型を自動的に検出し、それに応じて実行することで、報酬計算プロセスがノンブロッキング状態を維持することを保証します。

ユーザー定義の報酬関数
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

ユーザーは、多様なシナリオ要件に対応するために、外部の生成報酬やルールベースの報酬を統合するなどして、カスタム報酬関数を定義できます。

これを容易にするため、Reward Loop は報酬モデルインターフェースを直接公開し、モデルベースのスコアリングを伴う複雑な報酬計算パイプラインを可能にします。
ユーザー定義の報酬関数は、以下のような外観になる可能性があります:

.. code:: python

   async def compute_score_gsm8k(
      data_source: str,
      solution_str: str,
      ground_truth: str,
      extra_info: dict,
      reward_router_address: str,
      reward_model_tokenizer: PreTrainedTokenizer,
   ):
      """報酬スコアを計算します。"""

      # ステップ 1: プロンプトとリクエストペイロードの準備
      grm_prompt = GRM_PROMPT_TEMPLATE.format(problem=extra_info["question"], solution=solution_str)
      messages = [{"role": "user", "content": grm_prompt}]
      sampling_params = {"temperature": 0.7, "top_p": 0.8, "max_tokens": 4096}
      chat_complete_request = {"messages": messages, **sampling_params}

      # ステップ 2: 報酬モデルへの非同期リクエストの送信
      # ここで、chat_complete はルーターアドレスへ非同期 HTTP リクエストを送信します
      result = await chat_complete(
         router_address=reward_router_address,
         chat_complete_request=chat_complete_request,
      )

      # ステップ 3: モデル応答の解析とスコアの抽出
      grm_response = result.choices[0].message.content.strip()
      try:
         score_str = grm_response.split("\n\n")[-1].strip()
         score = int(score_str)
      except Exception:
         score = 0

      return {"score": score}

`recipe/fapo` ディレクトリに実行可能なサンプルが提供されており、参考にできます。

報酬モデルとルーター
------------------------

柔軟でスケーラブルな報酬モデル計算をサポートするため、RewardLoop は複数の報酬モデルサーバー間のリクエストを調整する報酬ルーターを実装しています。

各報酬モデルは独立したサーバーとして動作し、ルーターに登録されます。
このルーターは、ロードバランシングを行いながらリクエストを登録された報酬サーバーに転送します。
この設計により、ユーザー定義の報酬関数には単一の統合されたルーターアドレスを公開でき、同じインターフェースを通じてさまざまな報酬モデルにシームレスにアクセスすることが可能になります。

`RewardModelManager`
~~~~~~~~~~~~~~~~~~

.. image:: https://github.com/yyDing1/verl-materials/blob/main/reward_loop_full.svg?raw=true

`RewardModelManager` は複数の報酬サーバーを起動し、それらを報酬ルーターに登録します。

.. code:: python

   class RewardModelManager:
      """報酬モデルマネージャー。"""

      def __init__(self, config: RewardModelConfig, worker_group: RayWorkerGroup = None):
         """
         報酬モデルマネージャーを初期化します。

         Args:
            config (RewardModelConfig): 報酬モデルの設定。
            worker_group (RayWorkerGroup, optional): ワーカーグループ。デフォルトは None。
         """
         self.config = config
         self.worker_group = worker_group
         self._initialize_llm_servers()
         self._initialize_router()
         if self.config.rollout.free_cache_engine:
            self.sleep()

報酬ルーター
~~~~~~~~~~~~~

ルーターは、ロードバランシングを行いながらリクエストを登録された報酬サーバーに転送する役割を担います。

- sglang 報酬サーバーの場合、リクエスト転送に sglang ルーターを直接使用します。
- vllm 報酬サーバーの場合、リクエストをディスパッチするために単純なラウンドロビン方式の ``NaiveRouter`` を実装しています。

.. code:: python

   class NaiveRouter:
      def __init__(
         self,
         worker_urls: list[str],
         max_connections: int = 1024,
         timeout: int = 60,
         max_attempts: int = 3,
         retry_delay: float = 2.0,
         verbose: bool = False,
      ):
         """最小限の非同期ロードバランシングルーター。"""
         self.verbose = verbose
         self.app = FastAPI()
         self.worker_urls = worker_urls
         self.request_counts = {url: 0 for url in worker_urls}

         self.max_connections = max_connections
         self.timeout = timeout
         self.max_attempts = max_attempts
         self.retry_delay = retry_delay

         self.app = FastAPI()

         # スタートアップ / シャットダウンフックの登録
         self.app.on_event("startup")(self._on_startup)
         self.app.on_event("shutdown")(self._on_shutdown)

         # キャッチオールプロキシルート
         self.app.api_route("/{endpoint:path}", methods=["GET", "POST"])(self._make_async_request)

         # aiohttp クライアントのプレースホルダー
         self.client = None

エージェント報酬ループ
----------------

Reward Loop は AgentLoop と統合でき、サンプルごとのロールアウトと報酬計算を可能にします。

.. image:: https://github.com/yyDing1/verl-materials/blob/main/agent_reward_loop.svg?raw=true