Multi-turn ロールアウトのサポート
==================================

最終更新日: 06/27/2025.

基本設定
~~~~~~~~~~

マルチターンロールアウトを有効にするには、ロールアウト設定で以下のフィールドを設定してください。

.. code-block:: yaml

    actor_rollout_ref: 
        rollout: 
            multi_turn: True
            name: "sglang"

この設定により、ロールアウト中のマルチターン対話のために `sglang` エンジンがアクティブになります。

カスタムツールの設定
~~~~~~~~~~~~~~~~~~~~~~~~~

カスタム環境対話ツールについては、``verl.tools.base_tool.BaseTool`` に基づいて独自のツールを実装できます。その後、これらのツール設定を YAML ファイルで指定します。

.. code-block:: yaml

    tools:
      - class_name: ""
        config: 
            type: native
        tool_schema:

ツール設定の例として、GSM8KTool\_example\_configuration\_を参照できます。その実装は gsm8k\_tool.py\_ で見つけることができます。

最後に、ロールアウト設定で ``tools_config_file`` を設定します。

.. code-block:: yaml

    actor_rollout_ref:
        rollout:
            tool_kwargs:
                tools_config_file: <path_to_tool_yaml_file>

これにより、アクターのロールアウトステップ中にカスタマイズされたツール動作の統合が可能になります。

対話のシミュレーションを伴うロールアウトを行いたい場合は、ロールアウト設定で ``interaction_config_file`` を設定できます。

.. code-block:: yaml

    interaction:
      - class_name: ""
        config: {}

.. code-block:: yaml

    actor_rollout_ref:
        rollout:
            interaction_config_file: <path_to_interaction_yaml_file>

ツールがマルチモーダル入力を生成する場合、`tool.execute()` の実装でマルチモーダル入力のリストを返す必要があります。

画像を返す前に、画像と動画を処理する必要があります。たとえば、Qwen2.5-VL を使用している場合は、次のコードを使用して表現（representation）を取得できます。

.. code-block:: python

    async def create(self, ...) -> tuple[str, ToolResponse]:
        ...
        from verl.utils.dataset.vision_utils import process_image, process_video

        img1 = process_image(img1)
        video1 = process_video(video1)

        # vllm では (image | video) キーが ("images" | "videos") ではなく ("image" | "video") であるため、画像/動画のリストを指定するには ("image" | "video") を使用する必要があります
        # リンク: https://github.com/vllm-project/vllm/blob/3c545c0c3b98ee642373a308197d750d0e449403/vllm/multimodal/parse.py#L205
        return instance_id, ToolResponse(image=[img1, ...], video=[video1, ...], text="...")

    async def execute(self, ...) -> Tuple[str | Dict[str, Any], float, dict]:
        ...
        from verl.utils.dataset.vision_utils import process_image, process_video

        img1 = process_image(img1)
        video1 = process_video(video1)

        # vllm では (image | video) キーが ("images" | "videos") ではなく ("image" | "video") であるため、画像/動画のリストを指定するには ("image" | "video") を使用する必要があります
        # リンク: https://github.com/vllm-project/vllm/blob/3c545c0c3b98ee642373a308197d750d0e449403/vllm/multimodal/parse.py#L205
        return ToolResponse(image=[img1, ...], video=[video1, ...], text="..."), 0, {}

ロールアウト中にマルチモーダル入力を正しく処理できるように、データセット設定で ``return_multi_modal_inputs: False`` を設定するように注意してください。
詳細については、Handling Multi-Modal Inputs in Datasets\_ セクションを参照してください。

MCP ツールの設定
~~~~~~~~~~~~~~~~~~~~~~

MCP 対話ツールについては、YAML ファイルを使用して柔軟に設定できます。一般的な設定は次のとおりです。

.. code-block:: yaml

    tools:
      - class_name: ""
        config:
            type: mcp
        mcp:
            mcp_servers_config_path: ./mcp_server.json
            tool_selected_list: {}

``tool_selected_list`` フィールドはオプションであり、サーバーから使用するツールを指定します。利用可能なすべてのツールを有効にしたい場合は、この属性を省略するだけでかまいません。また、``mcp_servers_config_path`` は、MCP サーバー設定を含む JSON ファイルを指します。たとえば：

.. code-block:: json

      {
          "mcpServers": {
              "SSE Server": {
                  "url": "your_server_url",
                  "auth_token": "your_server_api_token"
              },
              "STDIO Server": {
                  "command": "npx",
                  "args": ["-y", "server-mcp@0.2.1"],
                  "env": {
                    "SERVER_API_KEY": "your_server_api_token"
                  }
              }
          }
      }

MCP サーバーから返されるコンテンツ形式は異なる場合があるため、ユーザーは ``MCPBaseTool`` を継承し、`_parse_tool_result` メソッドをオーバーライドしてカスタムの解析ロジックを実装できます。

.. code-block:: python

   class MCPYourTool(MCPBaseTool):
       def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
           super().__init__(config, tool_schema)

       def _parse_tool_result(self, content: list) -> Tuple[str, dict]:
           ...

全体として、カスタムの実装と設定については、mcp\_search\_tool.py\_ および mcp\_tool\_config.yaml\_ を参照できます。

マルチターン トークン化
~~~~~~~~~~~~~~~~~~~~~~~

マルチターンのロールアウトのトークン化は課題をもたらします。チャットテンプレートを適用してメッセージリスト全体をトークン化した後、どのトークンがアシスタントメッセージに属するかを特定するのが困難になります。トークンリストはフラットであるため、メッセージの役割との直接的な対応関係がありません。

この問題に対処するため、私たちは**デルタベースのトークン化**戦略を採用します。LLM が新しいメッセージを生成するたびに、次の処理を行います。

1. 以前のすべてのメッセージ (`messages[:i]`) にチャットテンプレートを適用します。
2. 最新のメッセージ (`messages[:i+1]`) を含めて、再度チャットテンプレートを適用します。
3. これら 2 つのシリアル化されたメッセージ文字列間の**デルタ（差分）**のみをトークン化します。

これにより、損失マスクに含まれるのはアシスタントによって生成されたトークンのみであることが保証されます。

.. code-block:: python

   # トークナイザを使用する場合
   # add_generation_prompt=True を設定して、アシスタントプロンプト (例: "<|im_start|>assistant") を損失から除外します
   prev = tokenizer.apply_chat_template(messages[:i], add_generation_prompt=True, tokenize=False)
   curr = tokenizer.apply_chat_template(messages[:i+1], add_generation_prompt=False, tokenize=False)
   token_ids += tokenizer.encode(curr[len(prev):], add_special_tokens=False)
   loss_mask += [1] * len(token_ids)  # 新しいアシスタントトークンのみをマスク

.. code-block:: python

   # プロセッサを使用する場合
   # add_generation_prompt=True を設定して、アシスタントプロンプト (例: "<|im_start|>assistant") を損失から除外します
   prev = processor.apply_chat_template(messages[:i], add_generation_prompt=True, tokenize=False)
   prev_model_inputs = processor(text=prev, images=images, videos=videos, return_tensors="pt")[0].tolist()
   curr = processor.apply_chat_template(messages[:i+1], add_generation_prompt=False, tokenize=False)
   curr_model_inputs = processor(text=curr, images=images, videos=videos, return_tensors="pt")[0].tolist()
   token_ids += curr_model_inputs["input_ids"][len(prev_model_inputs["input_ids"]):]
   loss_mask += [1] * len(token_ids)  # 新しいアシスタントトークンのみをマスク

この方法は、完全なメッセージのトークン化と一貫した結果を生成することが検証されていますが、将来のモデルのチャットテンプレートによって互換性が失われる可能性があります。意図しない不整合を防ぐため、デフォルトでは、ロールアウトの最後にデルタベースのトークン化とフルトークン化の結果を比較します。

ログで次の警告が表示された場合は、ログ内の不一致のサブ文字列を確認できます。

.. code-block::

    Inconsistent training and inference tokenization detected. This may lead to unexpected behavior during training. Please review your chat template to determine if this is intentional. For more information, refer to the multiturn README.md.

トークン化の健全性チェックモードは、``actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode`` パラメータを使用して設定でき、以下の値を受け入れます。

- ``strict`` (デフォルト): デルタベースのトークン化結果と完全なトークン化結果の間で厳密な比較を実行し、差異があればすべて警告を発します。

- ``ignore_strippable``: 空白文字 (``\n``、``\t``、``\r``、スペース) の差異は無視しますが、意味のあるテキストの不一致は引き続きチェックします。これは、空白のバリエーションが予期され許容されるチャットテンプレートの問題をデバッグする場合に便利です。

- ``disable``: トークン化の健全性チェックを完全に無効にします。トークン化の不一致が予期されており、トレーニングに影響を与えないことが完全に検証されている場合にのみ使用してください。

設定例：

.. code-block:: yaml

    actor_rollout_ref:
        rollout:
            multi_turn:
                tokenization_sanity_check_mode: "ignore_strippable"  # 選択肢: "disable", "ignore_strippable", "strict"

データセットにおけるマルチモーダル入力の取り扱い
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

データセットにマルチモーダル入力（画像や動画など）が含まれている場合、データセット設定内の `return_multi_modal_inputs` フラグを設定することで、これらが各サンプルに事前処理されて含まれるかどうかを制御できます（RLHFDatasetで使用されます）。

- ``return_multi_modal_inputs: True`` (デフォルト): データセットは、各サンプルに対して `multi_modal_inputs` 辞書を事前処理して含めます。この辞書には、プロセッサによって生成されたモデルで処理可能な表現（例：画像テンソル、動画テンソルなど）が含まれます。これは、モデルがバッチ内にすべてのモダリティが存在することを期待する、シングルターンまたは SFT スタイルのトレーニングに役立ちます。

- ``return_multi_modal_inputs: False``: データセットには `multi_modal_inputs` フィールドは含まれません。これは、マルチターン RL またはツール拡張ロールアウトに推奨されます。この場合、モデルはロールアウト中に動的に新しいマルチモーダル入力を生成する可能性があり、バッチ内の競合や重複データを避けたい場合に適しています。


特殊なケース
^^^^^^^^^^^^^

一部のモデル（例：Qwen/QwQ-32B および Qwen3 シリーズ）は、チャットテンプレートのレンダリング中に内部的な推論コンテンツを削除します。その結果、メッセージの内容がターンごとに異なり、デルタベースのトークン化が不正確になる可能性があります。

たとえば、次の会話を考えてみましょう。

.. code-block:: python

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "<think>user asked about a simple math question.</think> 2 + 2 = 4."},
        {"role": "user", "content": "Explain why."},
        {"role": "assistant", "content": "<think>user wants to know the reasoning behind the answer. Search for a good explanation</think>",
         "tool_calls": [{"id": "tool1", "type": "search", "arguments": {"query": "Why is 2 + 2 = 4?"}}]},
        {"role": "tool", "content": "The sum of two and two is four because it is a basic arithmetic operation."},
        {"role": "assistant", "content": "<think>The tool provided a good explanation.</think>The sum of two and two is four because it is a basic arithmetic operation."}
    ]

1. Qwen/QwQ-32B は、チャットテンプレートを適用した後、最後のメッセージのアシスタントメッセージを除き、すべての推論コンテンツを削除します。

.. code-block:: text

    <|im_start|>system
    You are a helpful assistant.<|im_end|>
    <|im_start|>user
    What is 2 + 2?<|im_end|>
    <|im_start|>assistant
     2 + 2 = 4.<|im_end|>
    <|im_start|>user
    Explain why.<|im_end|>
    <|im_start|>assistant
    <tool_call>
    {"name": "", "arguments": {"query": "Why is 2 + 2 = 4?"}}
    </tool_call><|im_end|>
    <|im_start|>user
    <tool_response>
    The sum of two and two is four because it is a basic arithmetic operation.
    </tool_response><|im_end|>
    <|im_start|>assistant
    <think>The tool provided a good explanation.</think> The sum of two and two is four because it is a basic arithmetic operation.<|im_end|>

2. Qwen3 シリーズは、最後のユーザーメッセージより前のすべての推論コンテンツを削除します。

.. code-block:: text

    <|im_start|>system
    You are a helpful assistant.<|im_end|>
    <|im_start|>user
    What is 2 + 2?<|im_end|>
    <|im_start|>assistant
     2 + 2 = 4.<|im_end|>
    <|im_start|>user
    Explain why.<|im_end|>
    <|im_start|>assistant
    <think>
    user wants to know the reasoning behind the answer. Search for a good explanation
    </think>

    <tool_call>
    {"name": "", "arguments": {"query": "Why is 2 + 2 = 4?"}}
    </tool_call><|im_end|>
    <|im_start|>user
    <tool_response>
    The sum of two and two is four because it is a basic arithmetic operation.
    </tool_response><|im_end|>
    <|im_start|>assistant
    <think>
    The tool provided a good explanation.
    </think>

    The sum of two and two is four because it is a basic arithmetic operation.<|im_end|>

これを処理するために、システムメッセージとユーザーメッセージのみを含む**固定ベースの会話**にフォールバックします。このベースにはアシスタントメッセージや推論コンテンツが含まれないため、ターン間で一貫性が保たれます。

.. code-block:: python

    BASE_CHAT_HISTORY = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "I am a user."}
    ]
    prev = tokenizer.apply_chat_template(BASE_CHAT_HISTORY, add_generation_prompt=True, tokenize=False)
    curr = tokenizer.apply_chat_template([*BASE_CHAT_HISTORY, messages[i]], add_generation_prompt=False, tokenize=False)
    token_ids += tokenizer.encode(curr[len(prev):], add_special_tokens=False)
    loss_mask += [1] * len(token_ids)

この方法は Qwen3 シリーズではうまく機能します。しかし、Qwen/QwQ-32B には現在チャットテンプレートにバグがあります。fix\_ が提案されていますが、まだ採用されていません。それまでは、修正されたモデルリビジョンをダウンロードするために次のコマンドを使用してください。

.. code-block:: bash

    pip install huggingface_hub
    huggingface-cli download Qwen/QwQ-32B --revision refs/pr/81

.. _fix: https://huggingface.co/Qwen/QwQ-32B/discussions/81

トレーニングテンプレートと推論テンプレートの不一致
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

上記のプロセスによりデルタの不一致の問題は解消されますが、推論時のチャットテンプレートでの推論コンテンツの削除が新たな不一致を生じさせます。つまり、トレーニングでは完全な推論コンテンツを使用するのに対し、推論では使用しないという点です。

この不一致はモデルのパフォーマンスに予期せぬ影響を与える可能性があります。これを回避するため、トレーニングとロールアウトの両方で、推論を含む完全な応答を使用するようにデフォルトで設定しています。

ただし、このアプローチにはトレードオフがあります。

1. 長い推論コンテンツはコンテキストウィンドウを簡単に超過する可能性があり、特にマルチターンロールアウトでは顕著です。
2. ロールアウトと本番環境との間に不一致が生じます。本番環境でデフォルトのチャットテンプレートを使用する場合、モデルには過去のターンからの推論コンテンツが含まれなくなります。

私たちはこれらの問題の影響を評価中です。コンテキスト長の制限に遭遇した場合、または本番環境と一致するロールアウト（つまり、推論を除外する）を好む場合は、以下を有効にできます。

``actor_rollout_ref.rollout.multi_turn.use_inference_chat_template = True``

GSM8K マルチターン学習パフォーマンス  
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

GSM8K タスクでのマルチターンロールアウトの学習パフォーマンスについては、こちら_ を参照してください。

.. _HERE: https://wandb.ai/zhaochenyang20/gsm8k_async_rl/runs/1ro1r7om?nw=nwuserzhaochenyang20

.. _GSM8KTool_example_configuration: https://github.com/volcengine/verl/blob/main/examples/sglang_multiturn/config/tool_config/gsm8k_tool_config.yaml

.. _gsm8k_tool.py: https://github.com/volcengine/verl/blob/main/verl/tools/gsm8k_tool.py

.. _mcp_search_tool.py: https://github.com/volcengine/verl/blob/main/verl/tools/mcp_search_tool.py

.. _mcp_tool_config.yaml: https://github.com/volcengine/verl/blob/main/examples/sglang_multiturn/config/tool_config/mcp_tool_config.yaml

対話システム
~~~~~~~~~~~~~~~~~~

RL 学習中の動的な会話フィードバックについては、以下を参照してください。

.. toctree::
   :maxdepth: 1

   interaction_system

検索ツールの統合
~~~~~~~~~~~~~~~~~~~~~~~

.. toctree::
   :maxdepth: 1

   search_tool_example

コードの解説
~~~~~~~~~~~~~~~~~~~~~~~
コード実行フローについてより深く知りたい場合は、https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/tree/main/rlhf/verl/multi-turn/code-walk-through をお読みください。