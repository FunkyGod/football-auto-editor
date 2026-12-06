"""离线回归，不创建HTTP服务或后台任务工作器。"""
import unittest


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


if __name__ == "__main__":
    discovered = unittest.defaultTestLoader.discover("tests", pattern="test_*.py")
    suite = unittest.TestSuite(test for test in flatten(discovered) if not test.id().endswith("test_http_upload_and_task"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
