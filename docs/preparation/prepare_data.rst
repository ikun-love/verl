トレーニング後データ準備
========================================

最終更新日: 2025/02/09。

ポストトレーニングジョブを開始する前に、ポリシー学習用のデータを準備する必要があります。データは parquet 形式で保存する必要があります。

GSM8K、MATH、HelloSwag、Full\_hh\_rlhf など、さまざまなデータセットに対応するデータ前処理スクリプトが提供されています。他のデータセットを準備するには、次の手順に従う必要があります。データ前処理スクリプトは、2つの部分に分けることができます。

1. 第 1 の部分は共通部分であり、huggingface の ``datasets`` パッケージからデータセットをロードします。その後、``make_map_fn`` を使用してデータセットを前処理し、parquet 形式で保存します。

```python
import re
import os
import datasets

from verl.utils.hdfs_io import copy, makedirs
import argparse

# To extract the solution for each prompts in the dataset
# def extract_solution(solution_str): 
# ...


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='/opt/tiger/gsm8k')
    parser.add_argument('--hdfs_dir', default=None)

    args = parser.parse_args()

    num_few_shot = 5
    data_source = 'openai/gsm8k'

    dataset = datasets.load_dataset(data_source, 'main')

    train_dataset = dataset['train']
    test_dataset = dataset['test']

        # Construct a `def make_map_fn(split)` for the corresponding datasets.
    # ...
        
    train_dataset = train_dataset.map(function=make_map_fn('train'), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn('test'), with_indices=True)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    train_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))

    makedirs(hdfs_dir)

    copy(src=local_dir, dst=hdfs_dir)
```

2. ユーザーは、異なるデータセットやタスクをサポートするために、``make_map_fn()`` 関数（および ``extract_solution``）を独自に実装する必要があります。

すでに GSM8k、MATH、Hellaswag、Full\_hh\_rlhf データセットのデータ前処理を実装しています。例として GSM8k データセットを取り上げます。

**GSM8K**

``make_map_fn`` では、各データフィールドは次の 5 つのフィールドで構成されている必要があります。

1. ``data_source``: データセットの名前。``RewardModel`` 内の対応する報酬関数をインデックス付けするために使用されます。
2. ``prompt``: このフィールドは、huggingface の ``chat_template`` 形式で構築される必要があります。``RLHFDataset`` 内のトークナイザーがチャットテンプレートを適用し、プロンプトをトークン化します。
3. ``ability``: タスクのカテゴリを定義します。
4. ``reward_model``: 現在、評価中には ``ground_truth`` フィールドのみを利用します。``ground_truth`` は ``extract_solution`` 関数によって計算されます。対応する報酬関数の実装が、この抽出された ``ground_truth`` と一致**していることに注意**してください。
5. ``extra_info``: 現在のプロンプトに関するいくつかの情報を記録します。現時点では使用されません。

```python
def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str) # extract the solution after ####
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split('#### ')[1].replace(',', '')
    return final_solution

instruction_following = "Let's think step by step and output the final answer after \"####\"."

# add a row to each data item that represents a unique id
def make_map_fn(split):

    def process_fn(example, idx):
        question = example.pop('question')

        question = question + ' ' + instruction_following

        answer = example.pop('answer')
        solution = extract_solution(answer)
        data = {
            "data_source": data_source,
            "prompt": [{
                "role": "user",
                "content": question
            }],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": solution
            },
            "extra_info": {
                'split': split,
                'index': idx
            }
        }
        return data

    return process_fn
```