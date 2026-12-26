"""独立命令的 JSON 输出保护。仅用于单线程命令入口，不在服务内重定向进程流。"""

import logging
import sys
from contextlib import ExitStack, contextmanager, redirect_stdout


@contextmanager
def diagnostics_to_stderr():
    """将可选后端的打印和终端日志暂转标准错误流，保留文件日志。"""
    log = logging.getLogger("ultralytics")
    stdout, stderr = sys.stdout, sys.stderr
    before = tuple(log.handlers)
    with ExitStack() as stack:
        for handler in before:
            if (
                isinstance(handler, logging.StreamHandler)
                and not isinstance(handler, logging.FileHandler)
                and handler.stream is not stderr
                and (handler.stream is stdout or handler.name == "ultralytics.utils.set_logging")
            ):
                old = handler.setStream(stderr)
                stack.callback(handler.setStream, old)
        with redirect_stdout(stderr):
            try:
                yield
            finally:
                # 首次导入时后端将临时标准流注册为长期流，离开命令时恢复。
                for handler in log.handlers:
                    if (
                        handler not in before
                        and handler.name == "ultralytics.utils.set_logging"
                        and isinstance(handler, logging.StreamHandler)
                        and handler.stream is stderr
                    ):
                        handler.setStream(stdout)
