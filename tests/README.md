# 离线测试

原 scripts/test_*.py 已集中到这里。模型和解算器的原始路径没有移动；清理前源码备份也保留。

本机可直接使用标准库 unittest，无需安装 pytest：

```bash
PYTHONPATH=scripts:scripts/data/bruce /home/user/miniconda3/envs/nudt/bin/python -m unittest discover -s tests -p test_bruce_common_capture_data.py
```

相同命令的 -p 可换为 test_bruce_contact_event_encoding.py 或 test_physical_hierarchy.py。这三组共6项已在整理后通过。其他历史测试涉及各自旧版协议，不代表全部旧数据导出副本仍保留。若使用安装了pytest的环境，conftest.py也会设置原源码搜索路径。
