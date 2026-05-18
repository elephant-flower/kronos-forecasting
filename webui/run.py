#!/usr/bin/env python3
"""
Kronos Web UI startup script
"""

import os
import sys
import subprocess
import webbrowser
import time
import socket


def check_port_available(port=7070):
    """Return (is_available, owner_info). owner_info is text for diagnostics."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(('0.0.0.0', port))
        return True, ''
    except OSError:
        owner_info = ''
        if os.name == 'nt':
            try:
                ps_cmd = (
                    f"$conn = Get-NetTCPConnection -LocalPort {port} -State Listen | Select-Object -First 1; "
                    "if ($conn) { $p = Get-Process -Id $conn.OwningProcess; "
                    "Write-Output (\"PID=\" + $p.Id + \" NAME=\" + $p.ProcessName + \" PATH=\" + $p.Path) }"
                )
                result = subprocess.run(
                    ['powershell', '-NoProfile', '-Command', ps_cmd],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                owner_info = (result.stdout or '').strip()
            except Exception:
                owner_info = ''
        return False, owner_info
    finally:
        sock.close()

def check_dependencies():
    """Check if dependencies are installed"""
    try:
        import flask
        import flask_cors
        import pandas
        import numpy
        import plotly
        print("✅ All dependencies installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def install_dependencies():
    """Install dependencies"""
    print("Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installation completed")
        return True
    except subprocess.CalledProcessError:
        print("❌ Dependencies installation failed")
        return False

def main():
    """Main function"""
    print("🚀 Starting Kronos Web UI...")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        print("\nAuto-install dependencies? (y/n): ", end="")
        if input().lower() == 'y':
            if not install_dependencies():
                return
        else:
            print("Please manually install dependencies and retry")
            return
    
    # Check model availability
    try:
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from model import Kronos, KronosTokenizer, KronosPredictor
        print("✅ Kronos model library available")
        model_available = True
    except ImportError:
        print("⚠️  Kronos model library not available, will use simulated prediction")
        model_available = False
    
    # Start Flask application
    print("\n🌐 Starting Web server...")

    # Preflight check: find an available port instead of failing on conflicts.
    base_port = int(os.environ.get('WEBUI_PORT', '7070'))
    selected_port = None
    selected_owner = ''
    for p in range(base_port, base_port + 11):
        available, owner_info = check_port_available(p)
        if available:
            selected_port = p
            break
        if p == base_port:
            selected_owner = owner_info

    if selected_port is None:
        print(f"❌ No available port in range [{base_port}, {base_port + 10}].")
        if selected_owner:
            print(f"🔎 Initial port owner info: {selected_owner}")
        return

    if selected_port != base_port:
        print(f"⚠️  Port {base_port} is occupied, switched to {selected_port}.")
        if selected_owner:
            print(f"🔎 Port {base_port} owner: {selected_owner}")
    
    # Set environment variables
    os.environ['FLASK_APP'] = 'app.py'
    os.environ['FLASK_ENV'] = 'development'
    
    # Start server
    try:
        from app import app
        print("✅ Web server started successfully!")
        print(f"🌐 Access URL: http://localhost:{selected_port}")
        print("💡 Tip: Press Ctrl+C to stop server")
        
        # Auto-open browser
        time.sleep(2)
        webbrowser.open(f'http://localhost:{selected_port}')
        
        # Start Flask application.
        # Disable auto-reloader by default to avoid interrupted requests that appear as "Network Error" in browser.
        debug_mode = os.environ.get('WEBUI_DEBUG', '0') == '1'
        app.run(debug=debug_mode, host='0.0.0.0', port=selected_port, use_reloader=False)
        
    except Exception as e:
        print(f"❌ Startup failed: {e}")
        print("Please check if port 7070 is occupied")

if __name__ == "__main__":
    main()
