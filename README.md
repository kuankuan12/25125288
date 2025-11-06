

设备信息
GPU: NVIDIA GeForce RTX 5060 Laptop
CPU: amd 8945hx 16 cores
内存: 32GB  RAM

环境设置
pip install -r requirements.txt
运行实验
python -m src.train --seed 42 --epochs 50
python -m src.test

消融实验


正常
python -m src.train --seed 42 --epochs 50 --pos-encoding pos-encoding --n-head 8
python -m src.test --seed 42 --pos-encoding pos-encoding --n-head 8

无位置编码
python -m src.train --seed 42 --epochs 50 --pos-encoding no-pos-encoding --n-head 8
python -m src.test --seed 42 --pos-encoding no-pos-encoding --n-head 8

无多头模型
python -m src.train --seed 42 --epochs 50 --pos-encoding pos-encoding --n-head 1
python -m src.test --seed 42 --pos-encoding pos-encoding --n-head 1

无位置编码 + 无多头模型
python -m src.train --seed 42 --epochs 50 --pos-encoding no-pos-encoding --n-head 1
python -m src.test --seed 42 --pos-encoding no-pos-encoding --n-head 1


输出文件

- `src/model_save/`: 模型检查点
  - `best.pt`: 最佳模型
  - `last.pt`: 最后模型
  - `metrics.txt`: 训练指标
- `results/`: 结果文件
  - `val_loss.png`: 验证loss曲线
  - `test_metrics.csv`: 测试集评估指标

学号 25125288
姓名 梁和宽