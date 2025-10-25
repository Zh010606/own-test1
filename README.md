# Two-Step GMM 估计：CRRA 消费-CAPM（作业 a 题）

本项目实现了对消费-CAPM Euler 方程的 Two-Step GMM 估计，仅针对 a 题：分别使用四个数据文件（NDS 与 PCEND，1959-1978 与 2000-2019）估计参数 β（主观贴现因子）与 γ（相对风险厌恶系数）。

## 一、环境与运行

- 依赖安装：
```bash
pip install -r requirements.txt
```

- 运行估计：
```bash
python two_step_gmm_estimation.py
```

- 运行结果：
  - 终端实时显示每个数据集的估计过程
  - 完整运行日志保存至 `gmm_estimation_output_YYYYMMDD_HHMMSS.txt`
  - 结构化结果保存至 `gmm_estimation_results.csv`

## 二、数据文件与字段

项目根目录需包含四个 Excel 文件：
- `NDS-1959-1978.xlsx`
- `NDS-2000-2019.xlsx`
- `PCEND-1959-1978.xlsx`
- `PCEND-2000-2019.xlsx`

关键字段（列名需与文件一致）：
- `observation_date`
- `per capita consumption`：人均消费（NDS 表示 PCEND+PCES，PCEND 表示非耐用品）
- `Real returns`：实际收益率（已通胀调整）

注：NDS 文件表示非耐用品与服务（PCEND+PCES）。

## 三、模型与设定

- Euler 矩条件（CRRA）：
\[ \phi_t(\theta) = \beta\, e^{(\gamma-1)\, \Delta c_{t+1}}\,(1+R_{t+1}) - 1 \]
- 工具变量（当期可观测）：
\[ z_t = [1,\ \Delta c_t,\ R_t] \]
- Two-Step GMM：
  1) Step 1：`W_1 = I` 估计初值；
  2) 用初值构造 `S = (1/T)\sum f_t f_t'`（`f_t = \phi_t z_t`），取 `W_2 = S^{-1}`；
  3) Step 2：用 `W_2` 重新估计。

## 四、主要代码结构与函数说明（two_step_gmm_estimation.py）

### 1) 顶层入口与输出管理

- `class Tee`
  - 实现输出重定向，同时将内容写入控制台和文件
  - 确保所有print内容都能实时保存到txt文件中

- `main()`
  - 创建带时间戳的输出文件 `gmm_estimation_output_YYYYMMDD_HHMMSS.txt`
  - 设置输出重定向，使用 `Tee` 类同时输出到控制台和文件
  - 构造四个数据文件列表
  - 依次调用 `load_and_process_data()` 读取/处理数据
  - 用 `TwoStepGMM.two_step_gmm()` 执行 Two-Step GMM 估计
  - 汇总与保存结果到 `gmm_estimation_results.csv`
  - 程序结束时恢复原始输出并提示输出文件路径

- `load_and_process_data(file_path, data_type)`
  - 读取 Excel，按 `observation_date` 排序
  - 取列：`per capita consumption` 为消费，`Real returns` 为实际收益
  - 计算 `Δc_{t+1} = ln C_{t+1} - ln C_t`
  - 时间对齐（关键修正）：
    - 用于矩的变量：`Δc_{t+1}`（记为 `dc_t1`）与 `R_{t+1}`（记为 `r_t1`）
    - 用于工具变量的变量：`Δc_t`（记为 `dc_t`）与 `R_t`（记为 `r_t`）
    - 构造 `Z_t = [1, dc_t, r_t]`（确保工具变量使用当期可观测信息）
  - 统一做有限值过滤 `np.isfinite()`
  - 返回字典：`consumption_growth`（`dc_t1`）、`returns`（`r_t1`）、`instruments`（`Z`）、`data_info`

### 2) TwoStepGMM 类

- `class TwoStepGMM`
  - 用于封装 Two-Step GMM 的各个步骤与统计量的计算。

- `moment_function(self, params, consumption_growth, returns)`
  - 输入：参数 `params = [β, γ]`，`consumption_growth = Δc_{t+1}`，`returns = R_{t+1}`
  - 输出：逐期矩函数值 `φ_t(θ)`，公式：
    `beta * exp((gamma - 1) * Δc_{t+1}) * (1 + R_{t+1}) - 1`

- `gmm_objective(self, params, consumption_growth, returns, instruments, weight_matrix)`
  - 计算样本矩均值：`ḡ(θ) = mean(φ_t(θ) * z_t)`
  - 返回 GMM 目标函数：`J(θ) = ḡ(θ)' W ḡ(θ)`

- `estimate_covariance_matrix(self, params, consumption_growth, returns, instruments)`
  - 向量化计算 `f_t = φ_t z_t`
  - 返回 `S = (1/T) * f^T f`（i.i.d. 情形下的一致估计）

- `two_step_gmm(self, consumption_growth, returns, instruments)`
  - Step 1：用 `W_1 = I` 最小化 `J_1(θ)` 得初值 `θ̂_1`
  - 用 `θ̂_1` 计算 `S`，构造 `W_2 = S^{-1}`（添加小正则项 `1e-10 * I` 保证可逆）
  - Step 2：以 `θ̂_1` 为初值，最小化 `J_2(θ)` 得最终估计 `θ̂_2`
  - 调用 `compute_standard_errors()` 计算标准误；`compute_j_statistic()` 计算 J 统计量（可忽略于本题）
  - 返回字典：`beta, gamma, beta_std, gamma_std, j_statistic, converged`

- `compute_standard_errors(self, params, consumption_growth, returns, instruments, weight_matrix)`
  - 使用正确的 Sandwich 公式：
    - `gbar(θ) = mean(φ_t(θ) z_t)`
    - 数值差分计算 `D = ∂gbar/∂θ'`（形状 k×p）
    - `S = (1/T) Σ f_t f_t'`，`f_t = φ_t z_t`
    - `Var(θ̂) = (D'WD)^{-1} D'WSWD (D'WD)^{-1}`
  - 添加数值稳定性检查，防止矩阵奇异
  - 返回两参数 `β, γ` 的标准误向量

- `compute_j_statistic(self, params, consumption_growth, returns, instruments, weight_matrix)`
  - 计算 `ḡ(θ)` 与 `J = T * ḡ(θ)' W ḡ(θ)`（卡方检验的统计量；本题不需要输出，但函数可复用）

## 五、实现细节与稳健性

- 参数边界：
  - `β ∈ (1e-6, 0.9999)`（避免贴近 1 带来数值问题）
  - `γ ∈ (-10, 20)`（放宽以避免局部贴边）
- 数值稳定性：
  - 在 `W_2 = S^{-1}` 前对 `S` 加入小正则 `1e-10 * I`
  - 发生奇异时回退使用伪逆
  - 在 Sandwich 公式计算中添加正则化项防止矩阵奇异
- 数据清洗：统一使用 `np.isfinite()` 过滤非有限值
- 输出管理：
  - 使用 `Tee` 类实现同时输出到控制台和文件
  - 自动生成带时间戳的输出文件名
  - UTF-8 编码确保中文字符正确保存

## 六、结果文件

- `gmm_estimation_output_YYYYMMDD_HHMMSS.txt`：完整的运行日志，包含所有print输出
- `gmm_estimation_results.csv`：结构化的估计结果，包含每个数据集的 `Beta, Gamma, Beta_Std, Gamma_Std, J_Statistic` 等
