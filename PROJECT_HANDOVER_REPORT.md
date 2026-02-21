# 项目接手报告（首次接手版）

## 1. 项目定位与目标

- 项目名称：`Multi-agent-conversation-for-disease-diagnosis`
- 目标：用多智能体（医生 + 监督者）对罕见病病例进行诊断推理，并输出结构化诊断结果，再用评估脚本进行打分。
- 技术框架：`pyautogen==0.2.32`（README 指定）、Python 脚本驱动、JSON 数据集。

参考：`README.md`

## 2. 仓库结构（核心）

- `main.py`：标准 MAC（多医生 + Supervisor）
- `main_ws.py`：带 Specialist 选择环节（先选专科，再会诊）
- `main_wo_supr.py`：不使用 Supervisor 的变体
- `evaluate.py`：使用 Teacher Agent 对输出结果自动评分，生成评估 CSV
- `utils/prompts.py`：核心提示词模板
- `utils/data.py`：数据集读取
- `utils/utils.py`：JSON 解析 + 重试装饰器
- `scripts/train.sh`、`scripts/eval.sh`：运行示例
- `dataset/rare_disease_302.json`：主数据集（302 例）
- `configs/config_list.json`：模型配置（tag 与 CLI 参数 `--model_name` 对齐）

## 3. 数据与输出

### 3.1 数据集

- 数据文件：`dataset/rare_disease_302.json`
- 元信息：
  - Name: `Rare Disease Cases 302`
  - Time: `2024-07-20 17:00:39`
  - Cases: `302`
  - 病种类型（Type）数量：`37`
- 每条病例字段：
  - `Type`
  - `Final Name`（真值诊断）
  - `Case URL`（作为输出文件名）
  - `Initial Presentation`
  - `Follow-up Presentation`

### 3.2 输出目录逻辑

- 训练输出根目录默认：`output/`
- `main.py` 输出：`output/MAC/<stage>/<model>/<num_doctors-n_round>/<times>/`
- `main_ws.py` 输出：`output/MAC_WS/<stage>/<model>/<num_specialists-n_round>/<times>/`
- `main_wo_supr.py` 输出：`output/MAC_WOEXPERT_WOCRITIC/<stage>/<model>/<num_doctors-n_round>/<times>/`
- 评估输出：把 `output` 替换为 `evaluation`（`evaluate.py` 内部逻辑）

## 4. 运行流程（你接手后最常用）

### 4.1 环境准备

1. Python 3.8（README 建议）
2. 安装依赖：
   - `pip install pyautogen==0.2.32`
   - 同时需要：`pandas`、`tqdm`（代码中直接 import）
3. 配置模型：编辑 `configs/config_list.json`
   - `tags` 里要有你传入 `--model_name` 的 tag（例如 `x_gpt4o`）

### 4.2 训练/推理

- 直接运行：
  - `sh scripts/train.sh`
- 或手动调用（示例）：
  - `python main.py --model_name x_gpt4o --stage inital --times 1 --num_doctors 4 --n_round 10`

### 4.3 评估

- 先确认 `--output_dir` 指向某次推理产物目录，再执行：
  - `python evaluate.py --model_name x_gpt4o --dataset_name rare_disease_302 --stage inital --output_dir <你的输出目录>`

## 5. 代码现状与关键风险

## 5.1 可直接运行但存在工程风险

- 缺少标准依赖清单：无 `requirements.txt` / `pyproject.toml` / `environment.yml`
- 缺少测试目录与 CI 配置：无自动化回归保护
- `README` 写结果目录为 `outputs/`，实际代码默认是 `output/`

## 5.2 明显不一致/潜在 bug

- 拼写不一致：
  - `inital`（代码与参数大量使用）与常见拼写 `initial` 不一致
  - `scripts/eval.sh` 用的是 `--stage inittal`（双 t），会触发 argparse `choices` 报错
- `main_ws.py` 中 `GroupChat(admin_name="Critic")`，但该脚本创建的管理员是 `Supervisor`，名称不一致可能导致行为异常
- `evaluate.py` 里：
  - `get_evaluate_prompts()` 返回顺序与接收变量顺序不匹配（变量命名与实际模板对不上）
  - `process_single_case` 用 `case_info["Recommended Tests"]`，但主流程输出键是 `Recommend Tests`（少了 `ed`），在 `--recom_test` 模式可能 KeyError

## 5.3 历史/实验脚本需谨慎

- `self-refine.py`、`self_consistency_1102.py` 依赖 `medcs.dataset`，而当前仓库无 `medcs` 包，属于历史或未清理实验代码，默认不可直接运行。

## 6. 接手优先级建议（建议按周推进）

### 第 1 优先级（当天完成）

1. 固化环境：
   - 新建 `requirements.txt`（至少锁定 `pyautogen/pandas/tqdm`）
2. 跑通最小闭环：
   - 先选 1 个 case（可临时改代码或复制脚本），确保从推理到评估完整跑通
3. 修正明显错误：
   - `scripts/eval.sh` 的 `inittal` -> `inital`
   - 校对 `Recommended Tests`/`Recommend Tests` 键名一致性

### 第 2 优先级（1 周内）

1. 参数与目录规范化：
   - 统一 `inital/initial` 命名（建议保留兼容别名，避免破坏旧结果）
   - 统一 README 与代码中的 `output/` 路径描述
2. 增加最小测试：
   - `prase_json` 的解析单测
   - 输出字段完整性校验（核心键是否存在）
3. 增加运行日志：
   - 每 case 写入失败原因，便于断点续跑与排障

### 第 3 优先级（后续优化）

1. 提升可复现性：增加随机种子、版本记录
2. 评估可靠性：区分模型自评偏差，补充规则评估或人工抽样评审
3. 代码清理：拆分主流程与 agent 工厂，减少重复逻辑

## 7. 接手者快速检查清单（可直接照做）

1. 检查 `configs/config_list.json` 的模型 tag 是否与 CLI 参数匹配
2. 确认网络/API Key 可用
3. 先跑 `main.py` 单 case 验证 JSON 输出格式
4. 再跑 `evaluate.py` 验证评分文件与 CSV 产出
5. 最后再扩大到全量 302 cases

---

如需，我可以在下一步直接帮你做一版“接手稳定化 PR”（修脚本错误 + 补 requirements + 加最小自检脚本），让你今天就能稳定复跑。
