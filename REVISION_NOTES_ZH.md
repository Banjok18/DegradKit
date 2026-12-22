# DegradKit 核心包修订说明

## 0.2.2.dev0 开发版许可调整

本版核心包采用 [DegradKit Core 非商业科研许可证 1.0](LICENSE)。
可用于非商业科学研究及论文复现，允许修改和分享。分享时须附上原版权声明
和完整许可文本，注明修改，并沿用相同条款。研究者可以发表自己的结果和图表，
包括在商业出版社的期刊上发表。商业产品开发、收费分析等用途须事先另获书面授权。

DegradKit 网页版保持闭源。核心包许可不涵盖网页端独立实现、托管服务和品牌图标。
[此前按 MIT 发布的 0.2.1](https://github.com/Banjok18/DegradKit/blob/20d9bc0d5d76211a919d2233bc487c000222d645/LICENSE)
仍保留原授权。本次调整未改动算法。具体条款见仓库根目录的英文许可文件。

## 0.2.1 TEDP 随机效应估计修订说明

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

