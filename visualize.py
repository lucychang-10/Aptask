import pandas as pd
import matplotlib.pyplot as plt

def visualize_performance(history):
    plt.scatter(history["difficulty"], history["actual_time"])
    plt.xlabel("Task Difficulty")
    plt.ylabel("Actual Completion Time")
    plt.title("Task Performance Overview")
    plt.show()
    # 顯示成功率趨勢
    history['success_rate'] = history['success'].expanding().mean()
    plt.plot(history['success_rate'])
    plt.xlabel("Number of Tasks")
    plt.ylabel("Success Rate")
    plt.title("Success Rate Over Time")
    plt.show()