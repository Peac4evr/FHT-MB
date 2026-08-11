"""
数据预处理脚本：将原始CSV数据转换为RecBole兼容的benchmark格式
使用留一法（leave-one-out）划分：每个用户的最后一次交互作为测试集

参考论文MBHT [12] 的数据预处理流程：
1. 数据过滤：移除交互数过少的用户和物品
2. 留一法划分：每个用户按时间排序，最后一条交互用于测试

输出格式（RecBole atomic file）：
session_id:token, item_id:token, item_id_list:token_seq, item_type_list:token_seq
"""
import os
import sys
import pandas as pd
import numpy as np
from collections import defaultdict

def preprocess_dataset(csv_path, output_dir, dataset_name,
                        min_user_inter=5, min_item_inter=5,
                        max_seq_length=200):
    """
    预处理数据集

    Args:
        csv_path: 原始CSV文件路径
        output_dir: 输出目录
        dataset_name: 数据集名称 (如 'tmall_beh', 'retail_beh')
        min_user_inter: 用户最少交互数
        min_item_inter: 物品最少交互数
        max_seq_length: 最大序列长度
    """
    print(f"Processing {dataset_name} from {csv_path}...")

    # 读取原始数据
    df = pd.read_csv(csv_path)
    print(f"Raw data: {len(df)} interactions, {df['user_id'].nunique()} users, {df['item_id'].nunique()} items")

    # 按用户和时间排序
    df = df.sort_values(['user_id', 'timestamp'])

    # 行为类型映射: pv=0, fav=1, cart=2, buy=3
    # 论文中购买行为通常是最高数值
    behavior_map = {'pv': 1, 'fav': 2, 'cart': 3, 'buy': 4}
    df['behavior_id'] = df['behavior'].map(behavior_map)

    # 重新映射user_id和item_id为连续整数
    user_ids = df['user_id'].unique()
    item_ids = df['item_id'].unique()
    user_id_map = {uid: i+1 for i, uid in enumerate(user_ids)}  # 从1开始，0留给padding
    item_id_map = {iid: i+1 for i, iid in enumerate(item_ids)}

    df['user_id'] = df['user_id'].map(user_id_map)
    df['item_id'] = df['item_id'].map(item_id_map)

    # 过滤：移除交互数过少的用户和物品（参考论文MBHT）
    # 第一轮：过滤用户
    user_counts = df.groupby('user_id').size()
    valid_users = user_counts[user_counts >= min_user_inter].index
    df_filtered = df[df['user_id'].isin(valid_users)]

    # 第二轮：过滤物品
    item_counts = df_filtered.groupby('item_id').size()
    valid_items = item_counts[item_counts >= min_item_inter].index
    df_filtered = df_filtered[df_filtered['item_id'].isin(valid_items)]

    # 注意：过滤后可能有用户不再满足最小交互数，需要迭代过滤
    # 简化为论文中的三轮过滤
    for _ in range(3):
        user_counts = df_filtered.groupby('user_id').size()
        valid_users = user_counts[user_counts >= min_user_inter].index
        df_filtered = df_filtered[df_filtered['user_id'].isin(valid_users)]

        item_counts = df_filtered.groupby('item_id').size()
        valid_items = item_counts[item_counts >= min_item_inter].index
        df_filtered = df_filtered[df_filtered['item_id'].isin(valid_items)]

    # 重新映射ID
    user_ids = df_filtered['user_id'].unique()
    item_ids = df_filtered['item_id'].unique()
    user_id_map = {uid: i+1 for i, uid in enumerate(user_ids)}
    item_id_map = {iid: i+1 for i, iid in enumerate(item_ids)}

    df_filtered['user_id'] = df_filtered['user_id'].map(user_id_map)
    df_filtered['item_id'] = df_filtered['item_id'].map(item_id_map)

    print(f"Filtered: {len(df_filtered)} interactions, {len(user_ids)} users, {len(item_ids)} items")

    # 按用户分组
    user_groups = df_filtered.groupby('user_id')

    train_data = []
    test_data = []

    for user_id, group in user_groups:
        # 按时间排序
        group = group.sort_values('timestamp')

        # 获取完整的交互序列
        item_seq = group['item_id'].tolist()
        type_seq = group['behavior_id'].tolist()

        # 留一法划分：最后一个"购买"行为作为测试目标
        # buy_type = 4 (在我们的映射中)
        buy_type = 4

        # 找到最后一个购买行为的位置
        buy_indices = [i for i, t in enumerate(type_seq) if t == buy_type]
        if len(buy_indices) == 0:
            continue  # 跳过没有购买行为的用户

        last_buy_idx = buy_indices[-1]

        if last_buy_idx == 0:
            continue  # 跳过第一次就是购买且无法构建训练序列的用户

        # 测试目标：最后一个购买
        test_item = item_seq[last_buy_idx]
        test_type = type_seq[last_buy_idx]

        # 训练序列：最后一个购买之前的所有交互
        train_item_seq = item_seq[:last_buy_idx]
        train_type_seq = type_seq[:last_buy_idx]

        if len(train_item_seq) == 0:
            continue

        # 训练目标：训练序列中的最后一个购买
        train_buy_indices = [i for i, t in enumerate(train_type_seq) if t == buy_type]
        if len(train_buy_indices) == 0:
            continue  # 训练序列中没有购买，跳过
        train_target = train_item_seq[train_buy_indices[-1]]

        # 测试序列：包含到最后一个购买的完整序列
        test_item_seq = item_seq[:last_buy_idx + 1]
        test_type_seq = type_seq[:last_buy_idx + 1]

        # 截断到最大长度
        if len(train_item_seq) > max_seq_length:
            train_item_seq = train_item_seq[-max_seq_length:]
            train_type_seq = train_type_seq[-max_seq_length:]

        if len(test_item_seq) > max_seq_length:
            test_item_seq = test_item_seq[-max_seq_length:]
            test_type_seq = test_type_seq[-max_seq_length:]

        # 转为空格分隔的字符串
        train_item_str = ' '.join(map(str, train_item_seq))
        train_type_str = ' '.join(map(str, train_type_seq))
        test_item_str = ' '.join(map(str, test_item_seq))
        test_type_str = ' '.join(map(str, test_type_seq))

        train_data.append({
            'session_id': user_id,
            'item_id': train_target,
            'item_id_list': train_item_str,
            'item_type_list': train_type_str,
        })

        test_data.append({
            'session_id': user_id,
            'item_id': test_item,
            'item_id_list': test_item_str,
            'item_type_list': test_type_str,
        })

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 写入.train.inter文件（使用Tab分隔符，符合RecBole默认格式）
    train_path = os.path.join(output_dir, f'{dataset_name}.train.inter')
    with open(train_path, 'w', encoding='utf-8') as f:
        f.write('session_id:token\titem_id:token\titem_id_list:token_seq\titem_type_list:token_seq\n')
        for row in train_data:
            f.write(f"{row['session_id']}\t{row['item_id']}\t{row['item_id_list']}\t{row['item_type_list']}\n")
    print(f"Train file: {len(train_data)} users -> {train_path}")

    # 写入.test.inter文件（使用Tab分隔符，符合RecBole默认格式）
    test_path = os.path.join(output_dir, f'{dataset_name}.test.inter')
    with open(test_path, 'w', encoding='utf-8') as f:
        f.write('session_id:token\titem_id:token\titem_id_list:token_seq\titem_type_list:token_seq\n')
        for row in test_data:
            f.write(f"{row['session_id']}\t{row['item_id']}\t{row['item_id_list']}\t{row['item_type_list']}\n")
    print(f"Test file: {len(test_data)} users -> {test_path}")

    print(f"Dataset {dataset_name} prepared successfully.")
    return len(user_ids), len(item_ids)


if __name__ == '__main__':
    # Tmall数据集
    tmall_csv = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                              'dataset', 'tmall.csv')
    tmall_output = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                 'dataset', 'tmall_beh')
    if os.path.exists(tmall_csv):
        preprocess_dataset(tmall_csv, tmall_output, 'tmall_beh',
                          min_user_inter=10, min_item_inter=10)

    # Taobao数据集
    taobao_csv = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                               'dataset', 'taobao.csv')
    taobao_output = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                  'dataset', 'taobao_beh')
    if os.path.exists(taobao_csv):
        preprocess_dataset(taobao_csv, taobao_output, 'taobao_beh',
                          min_user_inter=5, min_item_inter=5)
