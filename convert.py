import json


def jsonl_to_embedding_atlas(jsonl_file_path, output_file_path):
    embeddings = []
    metadata = []

    with open(jsonl_file_path, 'r') as f:
        for line in f:
            record = json.loads(line.strip())

            # 提取向量
            embeddings.append(record['vector'])

            # 提取元数据（排除向量字段）
            meta_record = {k: v for k, v in record.items() if k != 'vector'}
            metadata.append(meta_record)

    # 创建 Embedding Atlas 格式
    atlas_data = {
        "embeddings": embeddings,
        "metadata": metadata
    }

    # 保存为 JSON 文件
    with open(output_file_path, 'w') as f:
        json.dump(atlas_data, f, indent=2)



if __name__ == '__main__':
    jsonl_to_embedding_atlas('embeddings.jsonl', 'atlas_data.json')