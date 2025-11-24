import pandas as pd
import random
from train_model import predict_time

# 傳統策略分派（隨機 or 循序）
def traditional_assign(members, tasks):
    assigned = []
    for i, task in tasks.iterrows():
        member = members.iloc[i % len(members)]  # 循序
        assigned.append({
            "task_id": task["task_id"],
            "member": member["name"],
            "predicted_time": random.uniform(2, 6)  # 模擬預測
        })
    return pd.DataFrame(assigned)

# AI 分派（根據模型預測每個成員完成時間）
def ai_assign(members, tasks, model):
    assigned = []
    for _, task in tasks.iterrows():
        best_member, best_time = None, float("inf")
        for _, member in members.iterrows():
            predicted_time = predict_time(model, member, task)
            if predicted_time < best_time:
                best_time = predicted_time
                best_member = member["name"]
        assigned.append({
            "task_id": task["task_id"],
            "member": best_member,
            "predicted_time": best_time
        })
    return pd.DataFrame(assigned)
