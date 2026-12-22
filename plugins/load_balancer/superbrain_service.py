"""Superbrain API Server - Windows Service Wrapper.

Installation:
    python superbrain_windows_service.py install
    python -m superbrain.winservice start
    python -m superbrain.winservice stop
    python -m superbrain.winservice restart
    python -m superbrain.winservice remove

Requires: pywin32 (pip install pywin32)
"""

import sys
import os
import subprocess
import win32serviceutil
import win32service
import win32event
import servicemanager
import socket


class SuperbrainService(win32serviceutil.ServiceFramework):
    _svc_name_ = "SuperbrainAPI"
    _svc_display_name_ = "Superbrain AI API Server"
    _svc_description_ = "Superbrain AI API Server - Local + Cloud AI load balancer"

    def __init__(self, args):
        win32serviceutil.ServiceFramework.__init__(self, args)
        self.hWaitStop = win32event.CreateEvent(None, 0, 0, None)
        self.process = None
        self.is_running = False

    def SvcStop(self):
        self.ReportServiceStatus(win32service.SERVICE_STOP_PENDING)
        self.is_running = False
        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=10)
            except Exception:
                self.process.kill()
            self.process = None
        win32event.SetEvent(self.hWaitStop)

    def SvcDoRun(self):
        self.is_running = True
        self.ReportServiceStatus(win32service.SERVICE_RUNNING)

        env = os.environ.copy()
        env["CLOUD_API_KEY"] = os.getenv("CLOUD_API_KEY", "")
        env["SUPERBRAIN_JWT_SECRET"] = os.getenv("SUPERBRAIN_JWT_SECRET", "superbrain-change-me-in-production")

        self.process = subprocess.Popen(
            [sys.executable, "-m", "superbrain.api_server", "--port", "8765", "--host", "127.0.0.1"],
            env=env,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )

        while self.is_running:
            result = win32event.WaitForSingleObject(self.hWaitStop, 5000)
            if result == win32event.WAIT_OBJECT_0:
                break

        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except Exception:
                self.process.kill()
            self.process = None


if __name__ == "__main__":
    if len(sys.argv) == 1:
        win32serviceutil.HandleCommandLine(SuperbrainService)
    else:
        win32serviceutil.HandleCommandLine(SuperbrainService, sys.argv[1:])