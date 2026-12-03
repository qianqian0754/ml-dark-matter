NEW: ALL REDSHIFTS + ROT4
Read TRAIN_ALL_REDSHIFTS.txt first.
Use scripts/run_all_redshifts.ps1 or scripts/run_all_redshifts.sh for the new experiment.
The original z=0 instructions and historical results below are retained for reference.

统一暗物质预测基线 — 运行说明
================================

本交付只完成代码和流程验证。正式 GPU 实验未运行，不能据此宣称 U-Net、CNN 或随机森林谁更准确。
简短说明见 REPORT.html。正式运行结束后，程序会自动生成 results/formal/test/report.html。

1. 任务与数据
------------
输入：z=0 的原始 100×100 CDM+baryons 总质量投影图。
输出：SIDM0.1、SIDM0.3、SIDM1 三张原始单位投影图，以及对应 SIDM−CDM 差图。
原始数据必须是提供的 bahamas_matched.pkl。代码检查通道顺序、mask、有限正值及三投影配对。
只用四通道完整的 265 个晕、795 张投影。缺失标签不填零、不插值。
同一晕的三投影不跨集合。53 个晕（159 张图）留作内部测试，212 个晕（636 张图）作五折开发。
开发五折的晕数为 43、42、42、43、42；每次留一折验证。
按 CDM 质量相近的晕分块随机分配，seed=433。与 member1 的分配方法一致，但完整标签队列不同，故不是原 manifest。
原始 SHA256：f86c16868f4b5e42e0c73c802b1f2961cf3bcf3d476f6d8c7fd2dde8ac0b735c。
该文件是二维含重子总质量图；元数据缺少物理像素面积。profile 是原图值的环平均，不是三维密度。

2. 安装与正式运行
----------------
Python 3.10+。在本文件所在目录运行：

  python -m pip install -r requirements.txt
  python -m unittest discover -s tests -v

GPU 主机须预先装好适配该主机 CUDA 的 PyTorch。安装后检查：

  python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

Windows PowerShell 一键运行（脚本默认要求可用 GPU）：

  .\scripts\run_formal.ps1 -Data 'D:\data\bahamas_matched.pkl'

Linux / GPU 主机：

  bash scripts/run_formal.sh /path/to/bahamas_matched.pkl

分阶段运行，便于中断后续跑：

  python run.py prepare --data /path/to/bahamas_matched.pkl --cache work/cache_z0
  python run.py plan --cache work/cache_z0 --config configs/formal.json --out results/formal
  python run.py cv --cache work/cache_z0 --out results/formal
  python run.py select --out results/formal
  python run.py refit --cache work/cache_z0 --out results/formal
  python run.py evaluate --cache work/cache_z0 --out results/formal
  python run.py plot --out results/formal
  python run.py report --out results/formal

plan 记录代码哈希、数据指纹、配置、环境版本和完整任务矩阵。
cv 可用 --job 0 仅执行指定任务；任务编号见 job_matrix.csv。不同任务可独立运行。
正式配置有 230 个 CV 任务：180 个神经网络、45 个随机森林、5 个经典基线任务。
相同目录中的已完成任务可续跑；改代码、数据或配置时必须使用新的运行目录。
全部 CV 任务完成后才允许 select。不能只用较好的一折挑模型。
select 对每个模型家族按五折 out-of-fold、各种子、三截面的等晕平均 log10 MAE 选择配置。
refit 在全部 212 个开发晕上重训；每种子的轮数固定为该配置五折最佳轮数的中位数。
evaluate 只读取已固定的配置和重训模型，不根据测试表现重选目标、损失、轮数或种子。
主结果是三个固定种子预测的算术平均，同时报告每个种子。不是挑一个最好的种子。

Slurm 示例：scripts/slurm_cv_example.sh。账户、分区、环境和资源额度需按你的 GPU 平台填写。
脚本不会连接或提交任何远程任务。先 prepare/plan，再启动数组任务；全完成后执行 select/refit/evaluate/plot/report。
CV 重训 checkpoint、森林与缓存可能占用数 GB；原始 pickle 不随本代码包重复分发。

3. 三种目标与共同输入
--------------------
输入特征：Z=(log10(X)−mu)/std，另加 r/50。mu/std 只用当前训练折的 CDM 像素估计。
不做逐图归一化，不借用验证/测试统计量，不缩放到其他分辨率。

relative：q=(Y−X)/(X*s_sigma)，s_sigma 是该训练折每截面相对差值的标准差。
          解码 Yhat=X*(1+s_sigma*qhat)。
log_ratio：q=log10(Y/X)/std，解码 Yhat=X*10^(std*qhat)。
linear_delta：q=(Y−X)/S，S 是训练 CDM 的全局均值，解码 Yhat=X+S*qhat。

三种目标都输出相同原始单位的预测图；正式模型由验证结果选择，并不预设哪种更好。
解码后所有主方法都应用 Yhat>=10^-6*X，记录被修正的像素比例。
delta=Yhat−X。原始单位加法和 log 空间差值不能混写。

4. 模型与损失
-------------
U-Net：2 输入通道，16/32/64 编码宽度，2 次 max-pooling，双线性上采样，跳跃拼接，3 输出通道。
       每个卷积块为两层 3×3+ReLU；reflect padding；1×1 输出头从零初始化，初始预测为 identity。
CNN：2 输入通道，4 层 32 通道 3×3+ReLU 加一层 3 通道 3×3 输出；不池化，不用跳跃连接。
     内部有效感受野 11×11；边界采用反射填充。
二者训练时共享随机 D4 旋转/镜像；变换同步作用于 X 和全部 Y。没有新增独立物理晕。

每种架构和目标都比较 L=L1(qhat,q)+lambda*L_rad，lambda 为 0 或 0.1。
L_rad=mean_{map,sigma,ring} |mean_ring(Yhat−Y)| / mean_ring(X)。
环均值在线性空间算；每个 2 px 圆环等权。训练径向项使用约束前重建，评价使用统一正值约束。
不同目标的像素 L1 不同，不跨目标比较训练损失数值；模型选择统一用原始重建后的 log10 MAE。
AdamW，lr=0.001，weight_decay=0.0001，cosine 到 0.00001，batch=16，最多 80 轮，早停 12 轮。
seed=433/434/435；梯度范数裁剪 2；全记录训练曲线和验证分数。

随机森林：按训练图均匀抽 256 像素，200 棵树，max_depth=20，min_samples_leaf=20。
预测每个像素的三个目标。输入只有 CDM 对数值、半径、sigma=1/3/7 局部均值、局部标准差、
梯度幅值和整图平均值；没有 SIDM 特征、ID 特征或 target-derived 的中心。
森林使用标准 squared_error 准则，神经网络使用 L1；统一的是数据、输出和评价，并非算法的优化器。
森林也比较三种目标、五折和三个种子。特征由单张 CDM 即可计算；抽样不跨入验证/测试像素。

5. simple function 与经典对照
----------------------------
只采用用户选定的 f(r)=c*ln[a*(r+b)]/(r+b)。直接拟合训练晕的 SIDM−CDM 环平均，不拟合两条密度再取比。
每截面单独一组 (a,b,c)。同一晕三个投影先平均，再平均训练晕，各圆环等权最小二乘。
给定 b，线性拟合 c 和 h=c*ln(a)，然后优化 b，避免 a 的指数运算不稳定。
约束 a>0，b∈[0.05,500] px，c 可正可负；输出 a、log(a)、b、c、h 和边界命中标记。
预测 Yhat(x,y)=X(x,y)+f(r)。参数是经验拟合参数，不能直接解释成物理尺度。
拟合只用 r<50 的完整圆环；图角落 r>=50 使用同一公式外推，纳入全图像素评价并明确标识。
附加 identity、Gaussian（线性/log10 两域、sigma=0.25/0.5/1/2/4，五折选）和 log-affine 对照。
任何基线参数都不通过测试集拟合。

6. 评价和绘图
-------------
具体公式见 docs/METRICS.txt。主指标 log10 MAE；MAPE 的分母是真实 SIDM，径向变化误差分母是 CDM 环均值。
几何中心固定 (49.5,49.5)，25 个 2 px 圆环至 50 px。额外区域 [0,1)、[1,5)、[20,50)。
8 个扇区同时报告先平均再求绝对值、先取像素绝对值再平均的误差。
同晕投影先平均，晕之间等权；95% CI 按晕 bootstrap 1000 次。配对差也是晕级配对，不把像素当独立样本。
不确定性是给定训练模型时测试晕的抽样不确定性，不包含全部模型选择、仿真系统误差或跨红移变化。
零方差差图的相关系数记录为空，不伪造为 0 或 1。
图像色标统一；差图使用带正负号的对称色标。展示样本按最小原始 row 固定，不挑最好看的图。
二维像素指标使用全部 100×100；径向指标只用 r<50。不能混称同一个区域的同一种误差。
正式绘图输出 PNG/PDF 和原始表格，report 命令生成简短 HTML 报告。

7. 单张新图预测
--------------
  python run.py predict --model results/formal/final/unet_s433/checkpoint.pt --cdm new_cdm.npy --out predicted.npz --device cuda
  python run.py predict --model results/formal/final/random_forest_s433/forest.joblib --cdm new_cdm.npy --out rf_predicted.npz

以上是单种子推理；正式主表为三个种子平均。NPZ 包含 cdm、sidm_pred、delta、sigmas 和正值修正掩码。
输入必须为训练标定一致的原始正值 CDM 图，不接受截图、已作逐图归一化的图或 log 图。

8. 可选 V6 生成扩展和其他红移
----------------------------
  python -m dmbench.diffusion train --cache work/cache_z0 --config configs/formal.json --out results/diffusion_fold0 --fold 0
  python -m dmbench.diffusion predict --model results/diffusion_fold0/diffusion.pt --cdm new_cdm.npy --out draws.npz --seed 2026

保留 V6 原去噪网络、速度目标与平滑正值 clean estimate；换用统一 cohort、训练统计量和五折开发分区。
该扩展按固定种子的 8 次平均验证 log10 MAE 选 checkpoint，默认 12 步采样。只用开发集；不进入主模型排名。
采样分散程度不是经过校准的物理不确定性。若要正式比较 V6，需预先固定其独立实验方案。

其他红移应独立 prepare：例如 --redshift 0.125，并复制 formal.json 将 redshift 改为 0.125，使用独立 cache/out。
不能把不同红移的 match_id 当作跨快照物理谱系，因此本交付不混合快照训练。

9. 验证与来源
------------
  python -m unittest discover -s tests -v
  python scripts/smoke.py --work work/synthetic_check
  python scripts/verify_real_data.py --cache work/cache_z0 --work work/real_development_check

第二条用合成数据跑完整 5 折/选择/重训/评价/绘图/报告流程，所有图标明不是科研结果。
第三条只在真实开发集抽 4 个训练晕、2 个验证晕，核验全部 12 种神经网络组合、3 种森林目标和 V6 梯度/采样。
verification/ 保存本次检查记录；没有正式测试集效果表。
来源清单见 docs/source_inventory.json；整合取舍见 REPORT.html。
保留 member1 的分组验证、训练统计量与 CNN；member2 的原始差图与函数拟合；V6 的多截面、径向输入和差图诊断。
V6 原网络代码保存在 dmbench/v6_network.py。没有复用旧权重作为新五折模型，以免混入旧划分的训练信息。

参考：
U-Net 原论文 https://arxiv.org/abs/1505.04597
分组交叉验证 https://scikit-learn.org/stable/modules/cross_validation.html
随机森林接口 https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
BAHAMAS/SIDM 相关背景 https://arxiv.org/abs/2405.17566 （其任务是分类，不是本项目图到图回归的效果证据）
