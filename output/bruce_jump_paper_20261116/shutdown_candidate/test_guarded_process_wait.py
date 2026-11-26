import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from guarded_process_wait import stop_children, wait_with_heartbeat


class CleanupTests(unittest.TestCase):
    def test_wait_refreshes_heartbeat_during_slow_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            heartbeat = Path(directory) / 'heartbeat'
            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(1.2)'])
            try:
                self.assertEqual(wait_with_heartbeat(child, heartbeat, 2), 0)
                self.assertLess(time.time() - heartbeat.stat().st_mtime, 0.3)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()

    def test_timeout_does_not_silently_succeed(self):
        with tempfile.TemporaryDirectory() as directory:
            heartbeat = Path(directory) / 'heartbeat'
            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'])
            try:
                with self.assertRaises(subprocess.TimeoutExpired):
                    wait_with_heartbeat(child, heartbeat, 0.25)
                self.assertIsNone(child.poll())
            finally:
                child.kill()
                child.wait()

    def test_terminates_unresponsive_child_and_reports_it(self):
        with tempfile.TemporaryDirectory() as directory:
            heartbeat = Path(directory) / 'heartbeat'
            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'])
            try:
                self.assertEqual(stop_children({'child': child}, heartbeat), ['child'])
                self.assertIsNotNone(child.poll())
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()


if __name__ == '__main__':
    unittest.main()
