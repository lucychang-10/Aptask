import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# 訓練AI模型
def train_ai_model(history):
    if len(history) < 5:
        print("資料不足，使用預設模型")
        return LinearRegression()

    features = history[["speed", "accuracy", "focus", "difficulty"]]
    target = history["actual_time"]
    model = LinearRegression()
    model.fit(features, target)
    joblib.dump(model, "ai_model.pkl")
    print("AI 模型已訓練完成")
    return model

# 預測完成時間
def predict_time(model, member, task):
    # 假設任務難度會乘上成員特質的反比
    sample = pd.DataFrame([{
        "speed": member["speed"],
        "accuracy": member["accuracy"],
        "focus": member["focus"],
        "difficulty": task["difficulty"]
    }])
    return model.predict(sample)[0]
