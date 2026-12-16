#!/usr/bin/env python3
import os
import sys

# Set environment variables BEFORE importing superbrain modules
os.environ['SUPERBRAIN_JWT_SECRET'] = 'evVOzy3UiIdaAPy0LE7H07QlMAUGsOV5vWqhHw7bqr4='
os.environ['CLOUD_API_KEY'] = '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'

# Import and run the server
from superbrain.api_server import main

if __name__ == '__main__':
    sys.argv = ['superbrain.api_server', '--port', '8765', '--host', '127.0.0.1']
    main()