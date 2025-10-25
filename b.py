import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import inv
import warnings
import sys
from datetime import datetime
warnings.filterwarnings('ignore')

class Tee:
    """将输出同时打印到控制台和文件"""
    def __init__(self, *files):
        self.files = files
    
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    
    def flush(self):
        for f in self.files:
            f.flush()

class TwoStepGMM:
    """
    Two-Step GMM 估计 CRRA 消费-CAPM 模型
    估计参数: β (主观贴现因子) 和 γ (风险厌恶系数)
    """
    
    def __init__(self):
        self.beta = None
        self.gamma = None
        self.std_errors = None
        self.j_stat = None
        self.converged = False
        
    def moment_function(self, params, consumption_growth, returns):
        """
        定义 moment 函数: φ_t(θ) = βe^{(γ-1)Δc_{t+1}}(1+R_{t+1}) - 1
        
        Parameters:
        -----------
        params : array
            [β, γ] 参数向量
        consumption_growth : array
            消费增长率 Δc_{t+1} = ln(C_{t+1}) - ln(C_t)
        returns : array
            实际收益率 R_{t+1}
            
        Returns:
        --------
        moments : array
            moment 函数值
        """
        beta, gamma = params
        
        # 计算 moment 函数
        moments = beta * np.exp((gamma - 1) * consumption_growth) * (1 + returns) - 1
        
        return moments
    
    def gmm_objective(self, params, consumption_growth, returns, instruments, weight_matrix):
        """
        GMM 目标函数: J(θ) = g_T(θ)' W g_T(θ)
        
        Parameters:
        -----------
        params : array
            [β, γ] 参数向量
        consumption_growth : array
            消费增长率
        returns : array
            实际收益率
        instruments : array
            工具变量矩阵 (T x k)
        weight_matrix : array
            权重矩阵 W
            
        Returns:
        --------
        objective : float
            GMM 目标函数值
        """
        # 计算 moment 函数
        moments = self.moment_function(params, consumption_growth, returns)
        
        # 计算样本矩条件: g_T(θ) = (1/T) Σ φ_t(θ) z_t
        sample_moments = np.mean(moments.reshape(-1, 1) * instruments, axis=0)
        
        # GMM 目标函数
        objective = sample_moments.T @ weight_matrix @ sample_moments
        
        return objective
    
    def estimate_covariance_matrix(self, params, consumption_growth, returns, instruments):
        """
        估计协方差矩阵 S = (1/T) Σ f_t f_t'，其中 f_t = φ_t(θ) z_t
        
        Parameters:
        -----------
        params : array
            参数估计值
        consumption_growth : array
            消费增长率
        returns : array
            实际收益率
        instruments : array
            工具变量矩阵
            
        Returns:
        --------
        cov_matrix : array
            协方差矩阵估计
        """
        # f_t = phi_t * z_t
        phi = self.moment_function(params, consumption_growth, returns)   # (T,)
        f = phi[:, None] * instruments                                  # (T, k)
        S = (f.T @ f) / f.shape[0]                                      # (k, k)
        return S
    
    def two_step_gmm(self, consumption_growth, returns, instruments):
        """
        执行 Two-Step GMM 估计
        
        Parameters:
        -----------
        consumption_growth : array
            消费增长率
        returns : array
            实际收益率
        instruments : array
            工具变量矩阵
            
        Returns:
        --------
        results : dict
            估计结果
        """
        T = len(consumption_growth)
        k = instruments.shape[1]
        
        # 第一步 GMM: 使用单位权重矩阵
        print("执行第一步 GMM 估计...")
        weight_matrix_1 = np.eye(k)
        
        # 初始参数值
        initial_params = [0.99, 2.0]  # [β, γ]
        
        # 参数边界约束
        bounds = [(1e-6, 0.9999), (-10.0, 20.0)]  # β ∈ [1e-6, 0.9999], γ ∈ [-10, 20]
        
        # 第一步优化
        result_1 = minimize(
            self.gmm_objective,
            initial_params,
            args=(consumption_growth, returns, instruments, weight_matrix_1),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 1000}
        )
        
        if not result_1.success:
            print(f"第一步 GMM 优化失败: {result_1.message}")
            return None
        
        beta_1, gamma_1 = result_1.x
        print(f"第一步估计结果: β = {beta_1:.4f}, γ = {gamma_1:.4f}")
        
        # 估计协方差矩阵
        print("估计协方差矩阵...")
        cov_matrix = self.estimate_covariance_matrix(
            [beta_1, gamma_1], consumption_growth, returns, instruments
        )
        
        # 计算最优权重矩阵 - 添加数值稳定性
        try:
            # 添加小的正则化项防止奇异
            cov_matrix += 1e-10 * np.eye(cov_matrix.shape[0])
            weight_matrix_2 = inv(cov_matrix)
        except:
            print("协方差矩阵奇异，使用伪逆")
            weight_matrix_2 = np.linalg.pinv(cov_matrix)
        
        # 第二步 GMM: 使用最优权重矩阵
        print("执行第二步 GMM 估计...")
        result_2 = minimize(
            self.gmm_objective,
            [beta_1, gamma_1],  # 使用第一步结果作为初始值
            args=(consumption_growth, returns, instruments, weight_matrix_2),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 1000}
        )
        
        if not result_2.success:
            print(f"第二步 GMM 优化失败: {result_2.message}")
            return None
        
        beta_2, gamma_2 = result_2.x
        print(f"第二步估计结果: β = {beta_2:.4f}, γ = {gamma_2:.4f}")
        
        # 计算标准误
        print("计算标准误...")
        std_errors = self.compute_standard_errors(
            [beta_2, gamma_2], consumption_growth, returns, instruments, weight_matrix_2
        )
        
        # 计算 J-统计量
        j_stat = self.compute_j_statistic(
            [beta_2, gamma_2], consumption_growth, returns, instruments, weight_matrix_2
        )
        
        # 保存结果
        self.beta = beta_2
        self.gamma = gamma_2
        self.std_errors = std_errors
        self.j_stat = j_stat
        self.converged = True
        
        results = {
            'beta': beta_2,
            'gamma': gamma_2,
            'beta_std': std_errors[0],
            'gamma_std': std_errors[1],
            'j_statistic': j_stat,
            'converged': True
        }
        
        return results
    
    def compute_standard_errors(self, params, consumption_growth, returns, instruments, weight_matrix):
        """
        计算参数标准误 - 使用 Sandwich 公式
        Var(θ̂) = (D'WD)^{-1} D'WSWD (D'WD)^{-1}
        其中 D = ∂ḡ(θ)/∂θ', S = (1/T)Σf_t f_t', f_t = φ_t z_t
        """
        # gbar(theta) - 样本矩条件
        def gbar(theta):
            phi = self.moment_function(theta, consumption_growth, returns)   # (T,)
            f = phi[:, None] * instruments                                 # (T,k)
            return f.mean(axis=0)                                            # (k,)
        
        # 数值雅可比 D = ∂gbar/∂theta'  (k x p),  p=2
        eps = 1e-6
        theta = np.array(params, dtype=float)
        g0 = gbar(theta)
        D = np.zeros((g0.size, theta.size))
        for j in range(theta.size):
            th = theta.copy()
            th[j] += eps
            D[:, j] = (gbar(th) - g0) / eps
        
        # S 用第二步残差估计（与 two_step 里一致）
        phi = self.moment_function(theta, consumption_growth, returns)
        f = phi[:, None] * instruments
        S = (f.T @ f) / f.shape[0]
        
        # Sandwich 公式
        W = weight_matrix
        DW = D.T @ W
        middle = DW @ D
        
        # 数值稳定性：添加小的正则化项
        middle += 1e-10 * np.eye(middle.shape[0])
        middle_inv = np.linalg.inv(middle)
        
        Var = middle_inv @ (DW @ S @ W @ D) @ middle_inv
        
        se = np.sqrt(np.diag(Var))
        return se
    
    def compute_j_statistic(self, params, consumption_growth, returns, instruments, weight_matrix):
        """
        计算 J-统计量
        """
        T = len(consumption_growth)
        moments = self.moment_function(params, consumption_growth, returns)
        sample_moments = np.mean(moments.reshape(-1, 1) * instruments, axis=0)
        
        j_stat = T * sample_moments.T @ weight_matrix @ sample_moments
        
        return j_stat

def load_and_process_data(file_path, data_type):
    """
    加载和处理数据
    
    Parameters:
    -----------
    file_path : str
        数据文件路径
    data_type : str
        数据类型 ('NDS' 或 'PCEND')
        
    Returns:
    --------
    processed_data : dict
        处理后的数据
    """
    print(f"\n正在加载 {file_path}...")
    
    try:
        # 读取数据并排序
        df = pd.read_excel(file_path).copy()
        date_col = 'observation_date'
        if date_col in df.columns:
            df = df.sort_values(by=date_col).reset_index(drop=True)
        
        print(f"数据形状: {df.shape}")
        print(f"列名: {list(df.columns)}")
        
        # 根据数据类型选择消费数据
        if data_type == 'NDS':
            # 使用人均消费列
            cons_col = 'per capita consumption'
            C = df[cons_col].astype(float).values
            print(f"使用人均消费数据 ({cons_col})")
            
        elif data_type == 'PCEND':
            # 使用 PCEND 列并计算人均值
            pcend_col = 'PCEND'
            # 处理人口列名不一致的问题
            pop_col = 'population' if 'population' in df.columns else 'POPlutation'
            
            # 计算人均 PCEND 消费
            pcend_values = df[pcend_col].astype(float).values
            population_values = df[pop_col].astype(float).values
            C = pcend_values / population_values
            print(f"使用 PCEND 数据计算人均消费 (PCEND/{pop_col})")
            
        else:
            raise ValueError(f"未知的数据类型: {data_type}")
        
        # 提取实际收益率
        ret_col = 'Real returns'
        r = df[ret_col].astype(float).values
        
        # 计算消费增长率: Δc_{t+1} = ln(C_{t+1}) - ln(C_t)
        logC = np.log(C)
        dc = np.diff(logC)  # 长度 N-1, 表示 Δc_{t+1}
        
        # 构造：矩用 (dc_{t+1}, r_{t+1})，工具用 (1, dc_t, r_t)
        # 先得到 dc_t（长度与 dc_{t+1} 对齐）：把 dc 向后移一位
        dc_t = dc[:-1]    # Δc_t
        dc_t1 = dc[1:]    # Δc_{t+1}
        r_t = r[1:-1]     # R_t
        r_t1 = r[2:]      # R_{t+1}
        
        # 工具 Z_t = [1, Δc_t, R_t]
        Z = np.column_stack([np.ones_like(dc_t), dc_t, r_t])
        
        # 统一做有限值过滤
        valid = np.isfinite(dc_t1) & np.isfinite(r_t1) & np.all(np.isfinite(Z), axis=1)
        dc_t1 = dc_t1[valid]
        r_t1 = r_t1[valid]
        Z = Z[valid]
        
        print(f"有效观测值数量: {len(dc_t1)}")
        print(f"消费增长率统计: 均值={np.mean(dc_t1):.4f}, 标准差={np.std(dc_t1):.4f}")
        print(f"收益率统计: 均值={np.mean(r_t1):.4f}, 标准差={np.std(r_t1):.4f}")
        
        processed_data = {
            'consumption_growth': dc_t1,   # 用于矩: Δc_{t+1}
            'returns': r_t1,               # 用于矩: R_{t+1}
            'instruments': Z,              # 工具: (1, Δc_t, R_t)
            'data_info': {
                'file_path': file_path,
                'data_type': data_type,
                'T': len(dc_t1),
                'period': f"{df[date_col].iloc[0]} - {df[date_col].iloc[-1]}" if date_col in df.columns else ''
            }
        }
        
        return processed_data
        
    except Exception as e:
        print(f"加载数据时出错: {e}")
        return None

def main():
    """
    主函数：对四个数据集分别进行 Two-Step GMM 估计
    """
    # 创建输出文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"gmm_estimation_output_{timestamp}.txt"
    
    # 设置输出重定向
    with open(output_filename, 'w', encoding='utf-8') as f:
        # 重定向stdout到控制台和文件
        original_stdout = sys.stdout
        sys.stdout = Tee(sys.stdout, f)
        
        try:
            print("=" * 60)
            print("Two-Step GMM 估计 CRRA 消费-CAPM 模型")
            print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("=" * 60)
    
            # 定义数据文件
            data_files = [
                ('NDS-1959-1978.xlsx', 'NDS'),
                ('NDS-2000-2019.xlsx', 'NDS'),
                ('NDS-1959-1978.xlsx', 'PCEND'),  # 使用同一个文件但提取PCEND数据
                ('NDS-2000-2019.xlsx', 'PCEND')   # 使用同一个文件但提取PCEND数据
            ]
            
            results_summary = []
            
            for file_path, data_type in data_files:
                print(f"\n{'='*50}")
                print(f"处理数据集: {file_path} ({data_type})")
                print(f"{'='*50}")
                
                # 加载数据
                data = load_and_process_data(file_path, data_type)
                if data is None:
                    print(f"跳过 {file_path}，数据加载失败")
                    continue
                
                # 创建 GMM 估计器
                gmm_estimator = TwoStepGMM()
                
                # 执行 Two-Step GMM 估计
                results = gmm_estimator.two_step_gmm(
                    data['consumption_growth'],
                    data['returns'],
                    data['instruments']
                )
                
                if results is not None:
                    # 保存结果
                    result_row = {
                        'Dataset': file_path,
                        'Type': data_type,
                        'Period': data['data_info']['period'],
                        'Observations': data['data_info']['T'],
                        'Beta': results['beta'],
                        'Gamma': results['gamma'],
                        'Beta_Std': results['beta_std'],
                        'Gamma_Std': results['gamma_std'],
                        'J_Statistic': results['j_statistic']
                    }
                    results_summary.append(result_row)
                    
                    # 打印详细结果
                    print(f"\n估计结果:")
                    print(f"β (主观贴现因子): {results['beta']:.4f} (标准误: {results['beta_std']:.4f})")
                    print(f"γ (风险厌恶系数): {results['gamma']:.4f} (标准误: {results['gamma_std']:.4f})")
                    print(f"J-统计量: {results['j_statistic']:.4f}")
                    
                    # 经济解释
                    print(f"\n经济解释:")
                    print(f"- 时间贴现因子 β = {results['beta']:.4f} 表示消费者对未来消费的重视程度")
                    print(f"- 风险厌恶系数 γ = {results['gamma']:.4f} 表示消费者对消费波动的厌恶程度")
                    if results['beta'] > 0.95:
                        print(f"- β > 0.95 表明消费者相对重视未来消费")
                    if results['gamma'] > 1:
                        print(f"- γ > 1 表明消费者是风险厌恶的")
                else:
                    print(f"估计失败: {file_path}")
            
            # 汇总结果
            print(f"\n{'='*60}")
            print("所有数据集估计结果汇总")
            print(f"{'='*60}")
            
            if results_summary:
                summary_df = pd.DataFrame(results_summary)
                print(summary_df.to_string(index=False, float_format='%.4f'))
                
                # 保存结果到 CSV
                summary_df.to_csv('gmm_estimation_results.csv', index=False)
                print(f"\n结果已保存到 'gmm_estimation_results.csv'")
                
                # 简要分析
                print(f"\n简要分析:")
                print(f"- NDS 数据集平均 β: {summary_df[summary_df['Type']=='NDS']['Beta'].mean():.4f}")
                print(f"- PCEND 数据集平均 β: {summary_df[summary_df['Type']=='PCEND']['Beta'].mean():.4f}")
                print(f"- NDS 数据集平均 γ: {summary_df[summary_df['Type']=='NDS']['Gamma'].mean():.4f}")
                print(f"- PCEND 数据集平均 γ: {summary_df[summary_df['Type']=='PCEND']['Gamma'].mean():.4f}")
            else:
                print("没有成功估计的数据集")
                
        finally:
            # 恢复原始stdout
            sys.stdout = original_stdout
            
        print(f"\n所有输出已保存到文件: {output_filename}")

if __name__ == "__main__":
    main()