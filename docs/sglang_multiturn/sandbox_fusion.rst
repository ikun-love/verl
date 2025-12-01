```rst
=======================================
Sandbox Fusion ツール統合
=======================================

最終更新日: 06/10/2025.

Motivation (動機)
===========

- verl のユーザーとして、Actorロールアウト中に特定のツールをモデルに呼び出させ、その結果をトレーニングプロセスに取り込みたいと考えています。
- ByteDance の同僚が、コード実行ツールを通じたモデル能力の強化を目的とした論文を提案しました。
- 私たちの目標は、コード実行システムとして `sandbox-fusion` を使用し、推論エンジン（inference engines）のツール呼び出し機能をサポートし、`retools` の再実装をコミュニティに提供することです。

Sandbox Fusion + FaaS 統合による報酬計算 (Reward Compute)
=====================================================

- 現在のデータセットとタスクでは、モデルが生成したコードを実行して報酬を計算するためにローカルプロセスをランナーとして使用する類似の作業（例: Prime）がすでに存在します。
- これを基礎として、#1429 では報酬計算のランナーとして FaaS を統合することで設計を発展させています。

Goals (目標)
=====

- `sglang` のツール呼び出しプロトコルに適応し、sandbox fusion 用のツールを定義します。
- `async-rollout` プロセスと統合し、sandbox fusion ツールが asyncIO の規約に従うことを保証します。
- 429 エラーなどの問題を防止するために、基本的なレートリミッターを設計および実装します。

Non-Goals (目標外)
=========

- トレーニングの有効性についてはスコープ外とします。
- 可観測性（Observability）メトリクスは考慮しません。
- 分散フェイルオーバーおよびコンポーネントの耐故障性（fault tolerance）については対処しません。

Design Details (設計詳細)
==============

Tool Schema Definition (ツールスキーマの定義)
--------------------------------------

- 現在はコード実行のみが考慮されており、モデルからの JSON には `code` フィールドが必要です。
- 現時点では Python コードのみがサポートされているため、`language` パラメータは定義されていません。

.. code-block:: python

   OpenAIFunctionToolSchema(
       type="function",
       function=OpenAIFunctionSchema(
           name="code_interpreter",
           description="A tool for executing code.",
           parameters=OpenAIFunctionParametersSchema(
               type="object",
               properties={
                   "code": OpenAIFunctionPropertySchema(
                       type="string",
                       description="The code to execute.",
                       enum=None,
                   )
               },
               required=["code"],
           ),
           strict=False,
       )
   )

Configuration Parameters (設定パラメータ)
--------------------------

+----------------------------+--------------------------------------------------------------+
| パラメータ名             | 説明                                                       |
+============================+--------------------------------------------------------------+
| `num_workers`              | DP ごとにランナーにリクエストするワーカーのスレッド/プロセス数。 |
+----------------------------+--------------------------------------------------------------+
| `rate_limit`               | 並行コード実行のグローバル制限。デフォルト: 10                     |
+----------------------------+--------------------------------------------------------------+
| `default_timeout`          | 各コード実行のタイムアウト時間（秒）。デフォルト: 30                 |
+----------------------------+--------------------------------------------------------------+
| `default_language`         | デフォルトのプログラミング言語。デフォルト: "python"              |
+----------------------------+--------------------------------------------------------------+
| `enable_global_rate_limit` | グローバルなレート制限を有効にするかどうか。デフォルト: True       |
+----------------------------+--------------------------------------------------------------+
| `sandbox_fusion_url`       | veFaas サンドボックス実行サービスへの URL                       |
+----------------------------+--------------------------------------------------------------+

Rate Limiting Design (レート制限の設計)
-----------------------

Objective (目的):

- トークンバケットモデルを使用して、インフライト（未完了）リクエストの数を制限する。
- バックオフによるスターベーション（処理の飢餓状態）を避けるために、コードランナーへの送信順序を保証する。

Design Highlights (設計のハイライト):

- Ray Global Actor を、クラスタレベルでの単一インスタンス（singleton）の分散カウンターとして使用する。
- セマフォ（Semaphore）をカウントに使用し、順序を保持するために `acquire` と `release` を別々のスレッドプールで行う。
- 分離された（decoupled）`ExecutionWorker` のために、Ray の cloud-pickle を使用して関数をシリアル化する。

.. code-block:: python

   @ray.remote(concurrency_groups={"acquire": 1,"release": 10})
   class TokenBucketWorker:
       def __init__(self, rate_limit: int):
           self.rate_limit = rate_limit
           self.current_count = 0
           self._semaphore = threading.Semaphore(rate_limit)

       @ray.method(concurrency_group="acquire")
       def acquire(self):
           self._semaphore.acquire()
           self.current_count += 1

       @ray.method(concurrency_group="release")
       def release(self):
           self._semaphore.release()
           self.current_count -= 1

       def get_current_count(self):
           return self.current_count

   class ExecutionWorker:
       def __init__(self, enable_global_rate_limit=True, rate_limit=10):
           self.rate_limit_worker = self._init_rate_limit(rate_limit) if enable_global_rate_limit else None

       def _init_rate_limit(self, rate_limit):
           return TokenBucketWorker.options(name="rate-limiter", get_if_exists=True).remote(rate_limit)

       def execute(self, fn: Callable[..., T], *fn_args, **fn_kwargs) -> T:
           with ExitStack() as stack:
               stack.callback(self.rate_limit_worker.release.remote)
               ray.get(self.rate_limit_worker.acquire.remote())
               try:
                   return fn(*fn_args, **fn_kwargs)
               except Exception as e:
                   logger.warning(f"Error when executing code: {e}")

   def init_execution_pool(num_workers: int, enable_global_rate_limit=True, rate_limit=10, mode: PoolMode=PoolMode.ThreadMode):
       if mode == PoolMode.ThreadMode:
           return ray.remote(ExecutionWorker).options(max_concurrency=num_workers).remote(
               enable_global_rate_limit=enable_global_rate_limit,
               rate_limit=rate_limit
           )
       else:
           raise NotImplementedError("Process mode is not implemented yet")

Tool Implementation (ツール実装)
-------------------

- 複数の対話ラウンドにわたるリクエストを識別するために `instance_id` を使用します。
- `execution_pool` を使用して非同期呼び出しを実装します。
- ロールアウト完了後に状態をクリーンアップします。

.. code-block:: python

   class SandboxFusionTool(BaseTool):
       def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
           ...
           self.execution_pool = init_execution_pool(...)
           ...

       async def create(self, instance_id: Optional[str] = None, ...):
           ...

        async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> Tuple[str, float, dict]:
            code = parameters.get("code", "")
            timeout = parameters.get("timeout", self.default_timeout)
            language = parameters.get("language", self.default_language)
            if not isinstance(code, str):
                code = str(code)

            result = await self.execution_pool.execute.remote(self.execute_code,instance_id,code,timeout,language)
            self._instance_dict[instance_id]["reward"].append(result.strip())

            return result, result, {}

        def execute_code(self,instance_id,code,timeout=30,language="python"):
            result_status, metadata  = _process_single_case(0, None, None,self.sandbox_fusion_url, code, timeout, language)
            # we should always expect this since we don't have correct answer
            if metadata["run_status"] == "Finished":
                actual_output = metadata["stdout"] if metadata["stdout"] is not None else ""
                return actual_output
            else:
                return "no stdout here"

       async def calc_reward(self, instance_id: str, ...):
           ...

       async def release(self, instance_id: str, ...):
           ...

Test Plan (テスト計画)
=========

Unit Tests (単体テスト)
----------

- **test_tools_registration**: ツール登録と初期化のテスト。
- **test_rollout_req_creation**: `AsyncRolloutReq` が正しく構築されることの検証。
- **test_over_size_case**: `max_seq_len` を超えた場合にロールアウトが早期に終了することの確認。
- **test_tool_call_basic_case**: `sglang` の出力をモック化し、ツール呼び出しとその結果を検証。
- **test_tool_call_batch_case**: ツール呼び出しのバッチ処理をテスト。
- **test_basic_multi_process_init**: Ray グローバルアクターが単一インスタンスとして動作することを検証。
- **TestSingleNodeRateLimiterCase**: シングルノードモードでのレートリミッターの動作検証。
- **test_rotten_execution**: 関数エラーからレートリミッターが回復することを保証。
- **TestMultiNodeRateLimiterCase**: マルチノード環境での動作を検証。

e2e Tests (E2E テスト)
----------
e2e テストスクリプトは `tests/special_e2e` フォルダにあり、ファイル名は `tests/special_e2e/run_gsm8k_fsdp_sgl_multiturn_sf_tool.sh` です。

`'trainer.rollout_data_dir'` を設定することで、ロールアウトデータをローカルディスクにダンプできます。以下はそのロールアウトデータから抜粋したサンプルです。

.. code-block:: python

   {
     "input": "
     
     system\nYou are a math expert. You are given a question and you need to solve it step by step. Reasoning step by step before any tool call. You should use the `calc_gsm8k_reward` tool after step by step solving the question, before generate final answer at least once and refine your answer if necessary. Put your final answer in the format of `#### <answer>`.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"code_interpreter\", \"description\": \"A tool for executing code.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"code\": {\"type\": \"string\", \"description\": \"The code to execute.\", \"enum\": null}}, \"required\": [\"code\"]}, \"strict\": false}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>\n
     
     user\nJohn gets a bonus that's the same percentage every year.  Last year he made $100,000 and got a $10,000 bonus.  This year he makes $200,000.  How much will John make this year when adding both his total pay and bonus together? Let's think step by step and output the final answer after `####`.\n
     
     assistant\n",
     "output": "assistant\n<think>\nOkay, let's see. John gets a bonus that's the same percentage every year. Last year, he made $100,000 and got a $10,000 bonus. This year, he makes $200,000. The question is asking how much he'll make this year when adding both his total pay and bonus together.\n\nFirst, I need to figure out the percentage bonus he gets. Since the bonus is the same percentage each year, if I can find that percentage based on last year's details, I can apply it to this year's earnings to find this year's bonus. Then, I'll add that bonus to his total pay this year.\n\nLast year, he earned $100,000 and got a $10,000 bonus. To find the percentage, I can divide the bonus by his total earnings. So, 10,000 divided by 100,000. Let me calculate that.\n\n10,000 / 100,000 equals 0.1, which is 10% as a percentage. So, his bonus is 10% of his pay each year.\n\nThis year, he makes $200,000. So, the bonus this year would be 10% of 200,000. Let me compute that using the code interpreter to ensure accuracy.\n
     
     <tool_call>\n{\"name\": \"code_interpreter\", \"arguments\": {\"code\": \"total_pay_this_year = 200000\\nbonus_percentage = 10 / 100\\nbonus_this_year = total_pay_this_year * bonus_percentage\\ntotal_income_this_year = total_pay_this_year + bonus_this_year\\nprint(total_income_this_year)\", \"executes\": \"True\"}}\n</tool_call>\n
     
     tool\n220000.0\n\n
     
     assistant\n<think>\nSo the code shows that John's total income this year would be $220,000. This is consistent with the 10% bonus on last year's pay of $100,000, which was $10,000. Therefore, this year's bonus of $20,000 added to his total pay of $200,000 results in a total income of $220,000.\n\nI need to verify that there are no other factors at play. The problem states it's a constant percentage bonus each year, so there's no mention of changing percentages or other variables. Therefore, applying a straightforward percentage of 10% on this year's partial salary amount would result in $20,000. Adding that to his total pay gives $220,000. The calculation is correct and aligns with the question's parameters.\n</think>\n\n#### 220000.0",
     "score": 0,
     "step": 1
   }

here is the readable format version:

.. code-block:: python

   [system]
   
   You are a math expert. You are given a question and you need to solve it step by step. Reasoning step by step before any tool call. You should use the `calc_gsm8k_reward` tool after step by step solving the question, before generate final answer at least once and refine your answer if necessary. Put your final answer in the format of `#### <answer>`.
   
   # Tools
   
   You may call one or more functions to assist with the user query.
   
   You are provided with function signatures within <tools></tools> XML tags:
   <tools>
   {"type": "function", "function": {"name": "code_interpreter", "description": "A tool for executing code.", "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "The code to execute.", "enum": null}}, "required": ["code"]}, "strict": false}}
   </tools>
   
   For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
   <tool_call>
   {"name": <function-name>, "arguments": <args-json-object>}
   </tool_call>
   
   [user]
   
   John gets a bonus that's the same percentage every year.  Last year he made $100,000 and got a $10,000 bonus.  This year he makes $200,000.  How much will John make this year when adding both his total pay and bonus together? Let's think step by step and output the final answer after `####`.
   
   [assistant]
   
   <think>
   Okay, let's see. John gets a bonus that's the same percentage every year. Last year, he made $100,000 and got a $10,000 bonus. This year, he makes $200,000. The question is asking how much he'll make this year when adding both his total pay and bonus together.
   
   First, I need to figure out the percentage bonus he gets. Since the bonus is the same percentage each year, if I can find that percentage based on last year's details, I can apply it to this year's earnings to find this year's bonus. Then, I'll add that bonus to his total pay this year.
   
   Last year, he earned $100,000 and got a $10,000 bonus. To find the percentage, I can divide the bonus by his total earnings. So, 10,000 divided by 100,000. Let me calculate that.
   
   10,000 / 100,000 equals 0.1, which is 10% as a percentage. So, his bonus is 10% of his pay each year.
   
   This year, he makes $200,000. So, the bonus this year would be 10% of 200,000. Let me compute that using the code interpreter to ensure accuracy.
   <tool_call>
   {"name": "code_interpreter", "arguments": {"code": "total_pay_this_year = 200000\nbonus_percentage = 10 / 100\nbonus_this_year = total_pay_this_year * bonus_percentage\ntotal_income_this_year = total_pay_this_year + bonus_this_year\nprint(total_income_this_year)", "executes": "True"}}
   </tool_call>
   
   [tool]
   
   220000.0
   
   [assistant]
   
   <think>
   So the code shows that John's total income this year would be $220,000. This is consistent with the 10% bonus on last year's pay of $100,000, which was $10,000. Therefore, this year's bonus of $20,000 added to his total pay of $200,000 results in a total income of $220,000.
   
   I need to verify that there are no other factors at play. The problem states it's a constant percentage bonus each year, so there's no mention of changing percentages or other variables. Therefore, applying a straightforward percentage of 10% on this year's partial salary amount would result in $20,000. Adding that to his total pay gives $220,000. The calculation is correct and aligns with the question's parameters.
   </think>
   
   #### 220000.0


You can also use the `RolloutViewer` TUI tool to view the dumped rollout data:


.. code-block:: bash

    python scripts/rollout_viewer.py ${trainer.rollout_data_dir}


.. image:: https://github.com/user-attachments/assets/e34e5157-2880-4a21-afb2-73885d0dfb11
   :alt: RolloutViewer screenshot
```