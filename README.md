## 实验环境
- 操作系统：Windows11家庭中文版
- Python版本：3.11.10
- 依赖库版本：参见`requirements.txt`
- CUDA版本：12.4
- GPU：NVIDIA GeForce RTX 2050
- CPU：12th Gen Intel(R) Core(TM) i5-1235U 1.30GHz
- 内存：16.0GB
- 显存：4.0GB

## 数据集下载
- 数据集下载链接：https://huggingface.co/datasets/XiC1/nailong-dataset

## 运行方式
- 下载数据集后，将数据集的`train`压缩包解压到`./data/train`文件夹下，将数据集的`test`压缩包解压到`./data/test`文件夹下
- 运行`dataprocess.py`进行数据预处理
- 修改`train.py`的参数(`BATCH_SIZE` `EPOCHS` `MODEL`)之后运行进行模型训练，训练过程会记录到`./logs/logs/training.log`与`./logs/tensorboard/{模型名字}`
- 运行`predict.py`进行模型测试，结果会保存到`./logs/logs/predict.log`
- 在命令行中运行`tensorboard --logdir=./logs/tensorboard/{模型名字}`可以查看训练过程
- 若要重新开始实验，请在命令行运行`clean.bat`

## 实验结果
| model | Target Accuracy | Other Accuracy |
| :---: | :---: | :---: |
| ResNet50 | 73.89% | 98.53% |
| ResNeSt50 | 2.22% | 97.97% |
| ResNet50SE | 60.56% | 98.42% |