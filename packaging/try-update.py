"""Lets an installed app update itself from a pretend release on this computer:
try-update.py <package> <installed program>"""
import hashlib, http.server, json, os, subprocess, sys, threading

package, app = sys.argv[1], os.path.abspath(sys.argv[2])
data = open(package, "rb").read()
suffix = next(s for s in ("-windows-x64-setup.exe", "-macos-arm64.dmg", "-linux-x86_64.AppImage") if package.endswith(s))


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        url = f"http://127.0.0.1:{self.server.server_port}/package"
        latest = {"tag_name": "v999.0", "html_url": url, "assets": [
            {"name": "RotoForge-999.0" + suffix, "digest": "sha256:" + hashlib.sha256(data).hexdigest(), "browser_download_url": url}]}
        body = data if self.path == "/package" else json.dumps(latest).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
code = subprocess.run([app, "--self-test", "update.txt", "--test-update", f"http://127.0.0.1:{server.server_port}/latest"], timeout=300).returncode
print("exit code", code)
print(open("update.txt", encoding="utf-8").read())
sys.exit(code)
