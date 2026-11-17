# TEDP 随机效应估计修订说明

版本为 0.2.1。新的 TEDP 随机效应步骤来自本次提供的
`V2-D-04-TEDP_parameter_estimation.py`。

- 均值随机效应：迭代更新 rho、lambda 和非线性时间参数 d。
- 精度随机效应：迭代更新 rho、eta 和非线性时间参数 d。
- 联合随机效应：迭代更新 rho 和非线性时间参数 d。
- 线性模型的 d 始终为 1；rho 仍参与估计。
- 固定效应估计只提供初值，各随机效应配置分别估计自己的 rho。
- 迭代记录、最终参数、信息准则、诊断和寿命计算使用同一拟合结果。
- 包的五类模块组织和正文中的公开接口名称保持对应，详见
  `MANUSCRIPT_ALIGNMENT.md`。

调用方式保持为：

```python
fit = fit_model(
    data, "TEDP", time_form="power",
    random_effect="both",
    eta_dist="lognormal", lambda_dist="normal",
)
print(fit.parameters)
print(fit.history[["iter", "rho", "d", "loglik"]])
```

不同配置允许得到不同 rho，但数值上也可能接近或相同，程序不人为制造差异。
论文中已有案例数值是否精确重现，仍须用对应原始数据和原运行配置核算。

本次按你提供的原脚本恢复联合更新 rho。原有 saddlepoint 似然和后验矩
更新迭代也随之保留；此前审查中与这些近似有关的问题需要分别处理。

