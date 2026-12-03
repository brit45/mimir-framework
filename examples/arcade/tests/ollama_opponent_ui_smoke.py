#!/usr/bin/env python3
"""Verify that a local Ollama-compatible opponent trains Mímir in a board game."""
from x11_helpers import *
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading


class MockOllama(BaseHTTPRequestHandler):
    requests = []
    move_index = 0

    def do_POST(self):
        assert self.path == "/api/generate", self.path
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(payload)
        assert payload["stream"] is False
        assert payload["format"]["properties"]["move_index"]["type"] == "integer"
        body = json.dumps({"response": json.dumps({"move_index": self.move_index}), "done": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        time.sleep(5)

    def log_message(self, *_):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), MockOllama)
server.daemon_threads = True
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()
old_port = os.environ.get("MIMIR_ARCADE_OLLAMA_PORT")
old_model = os.environ.get("MIMIR_ARCADE_OLLAMA_MODEL")
os.environ["MIMIR_ARCADE_OLLAMA_PORT"] = str(server.server_port)
os.environ["MIMIR_ARCADE_OLLAMA_MODEL"] = "mock:latest"

try:
    def play(window):
        key(window, ord("o"))
        click(window, 750, 510)
        time.sleep(2.0)
        click(window, 750, 510)

    with tempfile.TemporaryDirectory(prefix="mimir-ollama-board-ui-") as directory:
        profiles = Path(directory) / "profiles"
        result = launch_board_window(["--game", "chess", "--frames", "240",
                                      "--player-profile", str(profiles)], play)
        state = next(item for item in result["board_sessions"] if item["game"] == "ÉCHECS")
        assert state["mimir_vs_ollama"] and state["ollama_model"] == "mock:latest", state
        assert not state["two_ai_selfplay"] and not state["human"], state
        assert state["moves"] >= 2 and state["ollama_moves"] > 0, state
        assert state["agents"][0]["moves"] > 0 and state["agents"][0]["updates"] > 0, state
        assert state["agents"][1]["updates"] == 0, state
        assert MockOllama.requests, "No local Ollama request was made"
        assert "Coups légaux" in MockOllama.requests[0]["prompt"]
        assert "Réponds seulement au JSON demandé" in MockOllama.requests[0]["prompt"]
        assert not state["ollama_error"], state
        resumed_result = launch_board_window(["--game", "chess", "--frames", "45",
            "--player-profile", str(profiles), "--resume-player"], lambda window: None)
        resumed = next(item for item in resumed_result["board_sessions"] if item["game"] == "ÉCHECS")
        assert resumed["checkpoint_loaded"] and resumed["mimir_vs_ollama"], resumed
        assert resumed["ollama_model"] == "mock:latest" and resumed["board"] == state["board"], resumed
        assert resumed["agents"][0]["current_fingerprint"] == state["agents"][0]["current_fingerprint"], resumed

        MockOllama.move_index = 999999
        def invalid_move(window):
            key(window, ord("o"))
            click(window, 750, 510)
            time.sleep(1.2)

        rejected_result = launch_board_window(["--game", "chess", "--frames", "180",
            "--player-profile", str(Path(directory) / "invalid")], invalid_move)
        rejected = next(item for item in rejected_result["board_sessions"] if item["game"] == "ÉCHECS")
        assert rejected["moves"] == 1 and rejected["paused"], rejected
        assert "index" in rejected["ollama_error"].lower(), rejected
    print("OLLAMA_BOARD_UI_OK local_http legal_move_selection shared_mimir_learning persisted_model")
finally:
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)
    if old_port is None:
        os.environ.pop("MIMIR_ARCADE_OLLAMA_PORT", None)
    else:
        os.environ["MIMIR_ARCADE_OLLAMA_PORT"] = old_port
    if old_model is None:
        os.environ.pop("MIMIR_ARCADE_OLLAMA_MODEL", None)
    else:
        os.environ["MIMIR_ARCADE_OLLAMA_MODEL"] = old_model
    lib.XCloseDisplay(display)
