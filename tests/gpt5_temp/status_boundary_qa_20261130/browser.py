import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Thread
import time
import tempfile
from unittest.mock import patch

scratch = Path(__file__).resolve().parent
root = scratch.parents[2]
sys.path.insert(0,str(root))
from deploy.storage_policy import checked_dir

scratch = checked_dir(scratch,100*2**20)
runtime = Path(tempfile.mkdtemp(dir=scratch,prefix='browser-center-'))
os.environ.update(AI2050_DIST_DIR=str(runtime/'dist'),AI2050_RESEARCH_DIR=str(runtime/'research'),
                  AI2050_NATIVE_DIR=str(runtime/'native'),AI2050_FRONTEND_DIST=str(scratch/'web'),
                  AI2050_SNAPSHOT_DISABLE='1',AI2050_DEV='1',AI2050_LOCAL_TOOLS='0',
                  AI2050_DIST_ADMIN_TOKEN='isolated-browser-test-only',TEMP=str(runtime),TMP=str(runtime))
import uvicorn
from deploy.center_app import create_app
from deploy import workspace_evidence
from tests.gpt5.test_prospective_evidence import ReceiptIndex

with socket.socket() as sock,patch.object(workspace_evidence.workspace,'archive',return_value=ReceiptIndex()):
    sock.bind(('127.0.0.1',0))
    server = uvicorn.Server(uvicorn.Config(create_app(),access_log=False,log_level='warning'))
    thread = Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True)
    thread.start()
    try:
        for _ in range(150):
            if server.started:
                break
            time.sleep(.1)
        assert server.started
        subprocess.run(['node',str(scratch/'browser.cjs'),str(sock.getsockname()[1])],check=True,timeout=100,cwd=root)
        os.environ.update(AI2050_PROJECT_QA_URL='http://127.0.0.1:'+str(sock.getsockname()[1]),
                          AI2050_PROJECT_QA_OUT=str(root/'tests/gpt5/result/status_boundary_failure_v1/public-browser'),
                          AI2050_PROJECT_QA_SCRATCH=str(runtime/'public-browser'))
        subprocess.run(['node',str(root/'tests/gpt5/test_project_overview.cjs')],check=True,timeout=130,cwd=root)
    finally:
        server.should_exit=True
        thread.join(8)
