"""InferForge 量化子系统。

子模块保持扁平，避免 `layers.ops` 回引时形成循环：
- base      量化方法接口与统计
- formats   int4/int8 打包、分组量化与反量化
- config    逐模块混合精度配置
- methods   W8A16 / W8A8 / W4A16 三种方法
- checkpoint 量化 checkpoint 的导出与加载
"""
