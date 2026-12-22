#!/usr/bin/env python3
import os
import sys

# Set environment variables — must be set before importing superbrain modules
# Use existing env values; do NOT hardcode secrets.
os.environ.setdefault('SUPERBRAIN_JWT_SECRET', os.getenv('SUPERBRAIN_JWT_SECRET', ''))
os.environ.setdefault('CLOUD_API_KEY', os.getenv('CLOUD_API_KEY', ''))

# Import and run the server
from superbrain.api_server import main
if __name__ == '__main__':
    sys.argv = ['superbrain.api_server', '--port', '8765', '--host', '127.0.0.1']
    main()