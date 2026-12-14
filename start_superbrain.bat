@echo off
set HERMES_SUPERBRAIN_DEV_MODE=1
set HERMES_SUPERBRAIN_MODEL=gem4q4
set HERMES_SUPERBRAIN_LOCAL_URL=http://127.0.0.1:1234
cd /d "C:\Users\User\hermes-superbrain-work"
python -m superbrain.api_server --port 8765 --host 127.0.0.1
