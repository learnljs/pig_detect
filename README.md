# pig_detect基于深度学习的猪只目标检测与计数系统

## 项目介绍
pig_detect 是一款面向智慧养殖的猪只智能识别工具，基于深度学习目标检测算法实现，可对图片、视频中的猪只进行精准定位、框选标注与实时计数。具备部署简单、运行高效、适配性强等特点，可用于养殖场监测、生猪统计、行为分析等场景。

## 功能特性
- 猪只目标检测与定位
- 实时统计猪只数量
- 支持图片与视频文件输入
- 可视化标注结果输出
- 轻量模型，快速推理
- 支持批量处理与扩展

## 项目结构

pig_detect/
├── .idea/           # 项目配置文件
├── .vscode/         # VSCode 配置
├── models/          # 深度学习模型文件
├── templates/       # 前端页面模板
├── utils/           # 工具函数库
├── app.py           # Web 服务入口
├── config.yaml      # 配置文件
├── predict.py       # 预测推理脚本
├── requirements.txt # 依赖清单
├── train.py         # 模型训练脚本
└── README.md        # 项目说明

## 快速开始

### 1. 克隆项目
git clone https://github.com/learnljs/pig_detect.git
cd pig_detect

### 2. 安装依赖
pip install -r requirements.txt

### 3. 运行预测
python predict.py

### 4. 启动 Web 服务（可选）
python app.py

## 应用场景
- 智慧猪场智能监控
- 生猪存栏自动统计
- 猪只区域行为分析
- 养殖可视化管理系统
- 智慧农业与畜牧相关研究

## 技术栈
- Python
- 深度学习目标检测
- OpenCV
- Flask/Web 服务
- 智慧养殖视觉算法

## 许可证
MIT License
