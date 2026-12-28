"""
一键启动后端进程

用法：
    python main.py            # HTTP 模式：HTTP API 服务（:8000；只读观察默认开）
    python main.py --cli      # 终端对话模式
    python main.py --port 9000
"""
from agent.main import main

if __name__ == "__main__":
    main()
