#!/usr/bin/env python3
"""
Startup script for the Entertainment Recommendation API
"""

import uvicorn
import os
import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def main():
    """Run the FastAPI application"""
    
    # Configuration
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    reload = os.getenv("RELOAD", "true").lower() == "true"
    log_level = os.getenv("LOG_LEVEL", "info")
    
    print(f"🚀 Starting Entertainment Recommendation API")
    print(f"   • Host: {host}")
    print(f"   • Port: {port}")
    print(f"   • Reload: {reload}")
    print(f"   • Log Level: {log_level}")
    print(f"   • Project Root: {project_root}")
    
    # Run the server
    uvicorn.run(
        "api.main:app",
        host=host,
        port=port,
        reload=reload,
        log_level=log_level,
        access_log=True
    )

if __name__ == "__main__":
    main()