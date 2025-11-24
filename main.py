import pandas as pd
import random
from assigner import traditional_assign, ai_assign
from train_model import train_ai_model, predict_time

# === Step 1: 載入基本資料 ===
members = pd.read_csv("data/members.csv")
tasks = pd.read_csv("data/tasks.csv")
history = pd.read_csv("data/history.csv")

print("成員資料：")
print(members)

print("\n任務資料：")
print(tasks)

# === Step 2: 選擇分派模式 ===
mode = input("\n請選擇分派策略 (1=傳統, 2=AI)：")

if mode == "1":
    assigned = traditional_assign(members, tasks)
elif mode == "2":
    model = train_ai_model(history)
    assigned = ai_assign(members, tasks, model)
else:
    print("輸入錯誤，預設使用傳統策略")
    assigned = traditional_assign(members, tasks)

print("\n分派結果：")
print(assigned)

# === Step 3: 模擬回報任務完成時間 ===
assigned["actual_time"] = assigned["predicted_time"].apply(lambda x: x + random.uniform(-0.5, 0.5))
assigned["success"] = assigned["actual_time"] < assigned["predicted_time"] * 1.1

# === Step 4: 儲存回報資料（累積歷史紀錄） ===
history = pd.concat([history, assigned], ignore_index=True)
history.to_csv("data/history.csv", index=False)
print("\n任務回報已更新至 history.csv")

