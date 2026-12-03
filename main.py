#!/usr/bin/env python3
"""Run ServeGate:  python3 main.py [port]"""
import sys
from servegate.server import serve

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    srv = serve(port=port)
    print(f"ServeGate listening on http://127.0.0.1:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
