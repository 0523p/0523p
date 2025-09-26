import os
import json
import logging
from dotenv import load_dotenv
from pymilvus import MilvusClient
from milvus_model.dense.openai import OpenAIEmbeddingFunction
from datasets import Dataset

# 加载环境变量
load_dotenv()

# 初始化 Milvus 客户端
client = MilvusClient(
    uri="http://192.168.31.19:19530",
    db_name="job",
    user='root',
    password='123456',
    timeout=12312,
    token='123456'
)

# 初始化嵌入函数
embedding_fn = OpenAIEmbeddingFunction(
    "bge-m3",
    "sk-8dI21IiNSXdLdz6K5c7d0bE1Fe2d46A99aB4AeEc8cAd8e1c",
    "http://192.168.63.1:3000/v1"
)

# 读取 q2sql_pairs.json 文件
with open("q2sql_pairs.json", "r", encoding="utf-8") as f:
    q2sql_pairs = json.load(f)


# 检索函数
def retrieve(collection: str, query_emb: list, top_k: int = 3, fields: list = None):
    try:
        results = client.search(
            collection_name=collection,
            data=[query_emb],
            limit=top_k,
            output_fields=fields
        )
        logging.info(f"[检索] {collection} 检索结果: {results}")
        return results[0] if results else []  # 返回第一个查询的结果列表
    except Exception as e:
        logging.error(f"[检索] 检索失败: {e}")
        return []


# 准备数据集
data = {
    "question": [],
    "answer": [],
    "contexts": []
}

print("正在处理数据并检索上下文...")

# 遍历每个问答对
for i, pair in enumerate(q2sql_pairs):
    question = pair["question"]
    sql_answer = pair["sql"]

    # 添加问题和答案
    data["question"].append(question)
    data["answer"].append(sql_answer)

    # 为问题生成嵌入向量
    try:
        q_emb = embedding_fn([question])[0]

        # 检索相关上下文（从不同知识库中检索）
        ddl_contexts = []
        q2sql_contexts = []
        desc_contexts = []

        # 从DDL知识库检索
        if client.has_collection("ddl_knowledge"):
            ddl_hits = retrieve("ddl_knowledge", q_emb.tolist(), top_k=2, fields=["ddl_text"])
            ddl_contexts = [ hit.get("entity").get("ddl_text") for hit in ddl_hits if hit.get("entity").get("ddl_text")]

        # # 从Q2SQL知识库检索
        # if client.has_collection("q2sql_knowledge"):
        #     q2sql_hits = retrieve("q2sql_knowledge", q_emb.tolist(), top_k=2, fields=["question", "sql_text"])
        #     q2sql_contexts = [
        #         f"问题: {hit.get('question', '')}\nSQL: {hit.get('sql_text', '')}"
        #         for hit in q2sql_hits if hit.get('question') and hit.get('sql_text')
        #     ]

        # 从数据库描述知识库检索
        if client.has_collection("dbdesc_knowledge"):
            desc_hits = retrieve("dbdesc_knowledge", q_emb.tolist(), top_k=3,
                                 fields=["table_name", "column_name", "description"])
            desc_contexts = [
                f"{hit.get('entity').get('table_name', '')}.{hit.get('entity').get('column_name', '')}: {hit.get('entity').get('description', '')}"
                for hit in desc_hits if hit.get('entity')
            ]


        # 合并所有上下文
        all_contexts = ddl_contexts  + desc_contexts

        # 如果没有检索到上下文，则使用默认值
        # if not all_contexts:
        #     all_contexts = [f"相关数据库信息用于生成SQL: {sql_answer}"]

        data["contexts"].append(all_contexts)

    except Exception as e:
        logging.error(f"处理问题 '{question}' 时出错: {e}")
        # 出错时使用默认上下文
        data["contexts"].append([f"相关数据库信息用于生成SQL: {sql_answer}"])

    if (i + 1) % 10 == 0:
        print(f"已处理 {i + 1}/{len(q2sql_pairs)} 条记录")

print(f"数据处理完成，共处理了 {len(data['question'])} 条记录")

# 将字典转换为Hugging Face的Dataset对象，方便Ragas处理
dataset = Dataset.from_dict(data)

# 打印示例数据
print("\n示例数据格式：")
print("问题:", data["question"][0])
print("答案:", data["answer"][0])
print("上下文:", data["contexts"][0][:2])  # 只显示前2个上下文



# 在 mysq-RAGAS.py 文件末尾添加以下代码

# 添加 RAGAS 评估部分
import numpy as np
from ragas.metrics import Faithfulness, AnswerRelevancy
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI
from ragas import evaluate

# 初始化 DeepSeek LLM 用于评估
llm = LangchainLLMWrapper(ChatOpenAI(
    model_name="deepseek-chat",
    openai_api_key="sk-670faf7ad85246439e258a1e197ab099",
    openai_api_base="https://api.deepseek.com"
))

print("\n=== 开始 RAGAS 评估 ===")

# 评估 Faithfulness
faithfulness_metric = [Faithfulness(llm=llm)]
print("正在评估忠实度...")
faithfulness_result = evaluate(dataset, faithfulness_metric)
faithfulness_scores = faithfulness_result['faithfulness']
faithfulness_mean = np.mean(faithfulness_scores) if isinstance(faithfulness_scores, (list, np.ndarray)) else faithfulness_scores
print(f"忠实度评分: {faithfulness_mean:.4f}")
embedding_function = OpenAIEmbeddingFunction("bge-m3", "sk-8dI21IiNSXdLdz6K5c7d0bE1Fe2d46A99aB4AeEc8cAd8e1c",
                                                  "http://192.168.63.1:3000/v1")

# 评估 AnswerRelevancy
answer_relevancy = [AnswerRelevancy(llm=llm, embeddings=embedding_function)]
print("正在评估答案相关性...")
relevancy_result = evaluate(dataset, answer_relevancy)
relevancy_scores = relevancy_result['answer_relevancy']
relevancy_mean = np.mean(relevancy_scores) if isinstance(relevancy_scores, (list, np.ndarray)) else relevancy_scores
print(f"相关性评分: {relevancy_mean:.4f}")

print("\n=== 最终评估结果 ===")
print(f"Faithfulness (忠实度): {faithfulness_mean:.4f}")
print(f"Answer Relevancy (相关性): {relevancy_mean:.4f}")

# 保存结果
results = {
    "faithfulness": float(faithfulness_mean),
    "relevancy": float(relevancy_mean),
    "faithfulness_scores": faithfulness_scores.tolist() if hasattr(faithfulness_scores, 'tolist') else faithfulness_scores,
    "relevancy_scores": relevancy_scores.tolist() if hasattr(relevancy_scores, 'tolist') else relevancy_scores
}

with open("mysql_ragas_evaluation_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("评估结果已保存到 mysql_ragas_evaluation_results.json")
