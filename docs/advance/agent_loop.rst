エージェントループ
====================

最終更新日: 07/17/2025.

.. versionadded:: 0.4.2
   [ステータス: アルファ]

.. warning::
   Agent Loop はすぐに使用可能ですが、今後のリリースで API が変更される可能性があります。

Agent Loop は、マルチターンロールアウトとエージェント強化学習のための汎用インターフェースとして設計されています。

**設計目標**:

- プラグイン可能なユーザー定義のエージェントループ
- さまざまな推論フレームワークに対応する標準的なリクエスト生成 API の提供
- 複数の推論サーバー間でのリクエストレベルのロードバランシングの提供

**非目標**:

- ツールの定義方法やツールの呼び出し方法

大まかな概要として、エージェントループにはプロンプトが与えられ、ユーザー定義のループ（LLM 生成 API の呼び出し、ツールの呼び出しなど）が実行され、最終的な出力が返されます。この最終出力は報酬として計算され、RL トレーニングのための軌跡（trajectory）として使用されます。

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/agent_loop_overview.svg?raw=true


API 設計
----------

``AgentLoopBase`` クラスはエージェントループの抽象化であり、ユーザーが実装する必要がある唯一のインターフェースは ``run`` メソッドです。
``run`` メソッドは、フォーマットが `[{"role": "user"}, {"content": "..."}]` のプロンプトメッセージと追加のサンプリングパラメータを受け取り、以下のようなユーザーが望むあらゆる処理を実行できます。

- LLM 生成 API の呼び出し
- ツールの呼び出し（ウェブ検索、データベースクエリ、コードサンドボックスなど）
- 環境との対話
- 反省（Reflection）
- ...

.. code:: python

   class AgentLoopBase(ABC):
       @abstractmethod
       async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
           """LLM サーバーおよび環境と対話するためにエージェントループを実行します。

           Args:
               sampling_params (Dict[str, Any]): LLM のサンプリングパラメータ。
               **kwargs: `verl.utils.dataset.RLHFDataset` からのデータセットフィールド。

           Returns:
               AgentLoopOutput: エージェントループの出力。
           """
           raise NotImplementedError

ユーザー定義のループを実行した後、``run`` メソッドは、プロンプトトークン ID、応答トークン ID、応答マスクを含む ``AgentLoopOutput`` を返す必要があります。

.. code:: python

   class AgentLoopOutput(BaseModel):
       """エージェントループの出力です。"""

       prompt_ids: list[int]
       """プロンプトトークン ID。"""
       response_ids: list[int]
       """LLM 生成トークン、ツール応答トークンを含む応答トークン ID。"""
       response_mask: list[int]
       """応答マスク。LLM 生成トークンの場合は 1、ツール応答トークンの場合は 0。"""

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/agent_loop_output.svg?raw=true

.. note::
   AgentLoopOutput は、与えられたプロンプトに対して 1 つの軌跡のみを出力します。複数の軌跡の出力については、現在議論中です。

アーキテクチャ設計
-------------------

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/agent_loop_architecture.png?raw=true

単一の PPO ステップは、ロールアウトとトレーニングの 2 つのフェーズで構成されます。ロールアウトフェーズでは、次のようになります。

1. PPOTrainer はデータセットからバッチをサンプリングし、``AgentLoopManager.generate_sequences`` を呼び出します。
2. AgentLoopManager は、すべての非同期 LLM サーバーインスタンスを ``wake_up`` させます。これにより、推論エンジン（vLLM/SGLang）とトレーニングエンジン（FSDP/Megatron-LM）間でウェイトの同期が行われます。
3. AgentLoopManager はバッチをチャンクに分割し、各チャンクを ``AgentLoopWorker`` に送信します。
4. AgentLoopWorker はチャンクを受け取り、プロンプトごとにユーザー定義の ``AgentLoopBase`` インスタンスを生成し、``run`` コルーチンを最後まで実行して ``AgentLoopOutput`` を取得します。

.. tip::
   AgentLoopWorker は複数のコルーチンを並行してスケジュールします。AgentLoopWorker の数が batch\_size と等しい場合、各ワーカーが 1 つのプロンプトを担当します。

エージェントループ内で、ユーザーが LLM の応答生成を必要とする場合：

5. ``AsyncLLMServerManager.generate`` を prompt\_ids とともに呼び出します。
6. AsyncLLMServerManager は、最初のターンではリクエストが最も少ないサーバーインスタンスを選択し、リクエストをそのサーバーに送信します。（その後のターンでは、リクエストは同じサーバーインスタンスに送信されます。）
7. AsyncLLMServer はリクエストを受け取り、model\_runner と IPC/RPC を発行し、応答を生成します。（vLLM と SGLang の間には若干の違いがあります。以下を参照してください。）

すべての AgentLoopWorker 内のすべてのプロンプトの処理が完了すると、AgentLoopManager は結果を収集し、PPOTrainer に返します。

8. AgentLoopManager はすべてのサーバーインスタンスを ``sleep`` させます。これにより、KV キャッシュが解放され、ウェイトが CPU メモリにオフロードされます。

AsyncLLMServer
~~~~~~~~~~~~~~

AsyncLLMServer は、次の 2 種類の生成 API を持つ LLM サーバーの抽象化です。

- `OpenAI チャット補完 <https://platform.openai.com/docs/api-reference/chat>`_: 与えられたチャット会話の応答を生成します。
- トークンイン・トークンアウト（Token in token out）: 与えられたトークン ID の応答 ID を生成します。

当社では vLLM および SGLang AsyncLLMServer を公式にサポートしており、これらは両方の API を実装し、十分にテストされています。
他の推論エンジンも、``AsyncServerBase`` クラスを実装することで容易にプラグイン可能です。

.. code:: python

   class AsyncServerBase(ABC):
       @abstractmethod
       async def chat_completion(self, raw_request: Request) -> JSONResponse:
           """OpenAI チャット補完 API。

           Args:
               raw_request (Request): 生の JSON リクエスト
           
           Returns:
               JSONResponse: JSON 応答

           API リファレンス: https://platform.openai.com/docs/api-reference/chat/create
           """
           raise NotImplementedError

       @abstractmethod
       async def generate(self, prompt_ids: list[int], sampling_params: dict[str, Any], request_id: str) -> list[int]:
           """プロンプト ID が与えられた場合の応答 ID を生成します。

           Args:
               prompt_ids (List[int]): プロンプト ID。
               sampling_params (Dict[str, Any]): サンプリングパラメータ。
               request_id (str): リクエスト ID。

           Returns:
               List[int]: 応答 ID のリスト。
           """
           raise NotImplementedError


チャット補完対トークンイン・トークンアウト
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. warning::
   以下の結論は、我々の最近の経験に基づいたものであり、調査および議論の対象となっています。

LangGraph、CrewAI、LlamaIndex などのほぼすべてのエージェントフレームワークは、OpenAI チャット補完 API を使用して LLM を呼び出し、チャット履歴をメッセージとして保持します。そのため、ユーザーはマルチターンロールアウトでチャット補完 API を使用することを期待するかもしれません。

しかし、DAPO におけるシングルターン学習や、`retool <https://github.com/volcengine/verl/tree/main/recipe/retool>`_ におけるマルチターン学習に関する最近の経験に基づくと、最終メッセージに適用されたトークン ID が、各ターンでプロンプト ID と応答 ID を連結して得られたトークン ID と一致しないことが判明しました。

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/multi_turn.png?raw=true

**この不整合はどこで発生するか？**

第一に、ツールパーサーがコンテンツを変更する可能性があります。例えば、

.. code:: json

   {"role": "assistant", "content": "Let me call a <tool_call>...</tool_call> and get the result"}

ツール呼び出しが抽出された後、メッセージは次のようになります。

.. code:: json

   {"role": "assistant", "content": "Let me call a and get the result", "tool_calls": [{"name": "foo", "arguments": "{}"}]}

抽出されたメッセージを再度エンコードしても、元の LLM によって生成された応答 ID とは一致しません。

第二に、`デコード・エンコード` も不整合を引き起こす可能性があります: `Agent-R1 issue#30 <https://github.com/0russwest0/Agent-R1/issues/30#issuecomment-2826155367>`_。

**この不整合がもたらす影響は？**

この不整合は、サービング/エージェントシステムにとっては大きな問題ではありませんが、RL トレーニングにとっては極めて重要です。
これは、軌跡がポリシーモデルの分布から逸脱する原因となります。最終的なチャット履歴メッセージに apply\_chat\_template を適用すると、シングルターンで PPO トレーニングが収束しないことさえ観察されています。

vLLM
^^^^

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/async_vllm.png?raw=true

vLLM の場合、Async LLM Engine はサーバーと同じプロセスで実行され、ModelRunner は FSDP/Megatron-LM ワーカーと同じプロセスで実行されます。
Async LLM Engine は ZeroMQ を介して ModelRunner と通信します。サーバーがリクエストを受信すると、エンジンを直接呼び出して応答 ID を生成します。

SGLang
^^^^^^

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/async_sglang.png?raw=true

SGLang の場合、Async LLM Engine は FSDP/Megatron-LM worker-0 と同じプロセスで実行され、ModelRunner として複数のサブプロセスを生成します。
また、Async LLM Engine は ZeroMQ を介して ModelRunner と通信します。サーバーがリクエストを受信すると、worker-0 をリモートで呼び出し、応答 ID を取得します。

AsyncLLMServerManager
~~~~~~~~~~~~~~~~~~~~~

AsyncLLMServerManager は複数の AsyncLLMServer インスタンスへのプロキシとして機能し、以下を提供します。

- ロードバランス: 最初のターンではリクエストが最も少ないサーバーインスタンスを選択し、リクエストを送信します。
- スティッキーセッション: request\_id をサーバーインスタンスにバインドし、その後のターンで同じ request\_id が同じサーバーインスタンスに送信されるようにします。

AsyncLLMServerManager は ``AgentLoopBase.__init__`` に渡されます。ユーザーがエージェントループ内で LLM と対話したい場合はいつでも、``AsyncLLMServerManager.generate`` を呼び出して応答 ID を生成できます。

.. code:: python

   class AsyncLLMServerManager:
       async def generate(
           self,
           request_id,
           *,
           prompt_ids: list[int],
           sampling_params: dict[str, Any],
       ) -> list[int]:
           """プロンプト ID からトークンを生成します。

           Args:
               request_id (str): スティッキーセッションのためのリクエスト ID。
               prompt_ids (List[int]): プロンプトトークン ID のリスト。
               sampling_params (Dict[str, Any]): チャット補完のためのサンプリングパラメータ。

           Returns:
               List[int]: 生成されたトークン ID のリスト。
           """
           ...

次へ
----

- :doc:`エージェント RL トレーニング<../start/agentic_rl>`: gsm8k データセットを使用したエージェント RL トレーニングのクイックスタート。
- `LangGraph 数式表現 <https://github.com/volcengine/verl/tree/main/recipe/langgraph_agent/example>`_: LangGraph を使用してエージェントループを構築する方法を示します。
- `Retool <https://github.com/volcengine/verl/tree/main/recipe/retool>`_: ツールエージェントを使用したエンドツーエンドの retool 論文再現。